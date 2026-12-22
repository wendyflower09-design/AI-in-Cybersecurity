"""Restore ct_srv_src while preserving the v1 examples, order, targets and weights."""
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data/training_18features_reweighted_v1"
OUT = ROOT / "data/training_19features_reweighted_v1"
SOURCES = {
    "UNSW": ROOT / "data/training_v1/train_samples.csv",
    "CIC17": ROOT / "data/dataset_candidates/mixed_source_v2/CIC17_Pcap_UNSW_features.csv",
}
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "model_report"))
import csv_reader
import prompter


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    old_report = json.loads((BASE / "preparation_report.json").read_text())
    for name, expected in old_report["sha256"].items():
        assert digest(BASE / name) == expected, f"Baseline changed: {name}"
    source_report = json.loads((ROOT / "data/training_18features_cic17_v1/preparation_report.json").read_text())
    for path in SOURCES.values():
        assert digest(path) == source_report["input_sha256"][str(path.relative_to(ROOT))]

    old_rows = read_csv(BASE / "train_samples.csv")
    manifest = read_csv(BASE / "sample_manifest.csv")
    old_examples = [json.loads(line) for line in (BASE / "train_18features_reweighted.jsonl").read_text(encoding="utf-8").splitlines()]
    features18 = [k for k in old_rows[0] if k not in {"label", "attack_cat"}]
    columns = features18 + ["ct_srv_src", "attack_cat", "label"]
    assert len(features18) == 18
    assert len(old_rows) == len(manifest) == len(old_examples) == 37102
    required = {source: {} for source in SOURCES}
    for i, (row, info) in enumerate(zip(old_rows, manifest), 1):
        assert int(info["training_row"]) == i
        index = int(info["source_data_row"])
        if index in required[info["source"]]:
            assert required[info["source"]][index] == row
        required[info["source"]][index] = row

    restored = {}
    rolling_audit = Counter()
    for source, path in SOURCES.items():
        history, counts = deque(), Counter()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream), 1):
                if source == "CIC17":
                    key = (row["srcip"], row["service"])
                    history.append(key)
                    counts[key] += 1
                    if len(history) > 100:
                        previous = history.popleft()
                        counts[previous] -= 1
                        if not counts[previous]:
                            del counts[previous]
                    if len(history) == 100:
                        rolling_audit["full_window_rows_checked"] += 1
                        rolling_audit["full_file_mismatches"] += int(int(row["ct_srv_src"]) != counts[key])
                if index not in required[source]:
                    continue
                old = required[source][index]
                fields = csv_reader.row_fields(row)
                assert all(fields[k] == old[k] for k in features18), (source, index)
                assert row["label"] == old["label"]
                category = row["attack_cat"] if source == "UNSW" else ("Normal" if row["category"] == "BENIGN" else "DoS")
                assert category == old["attack_cat"]
                value = int(row["ct_srv_src"])
                assert value >= 0
                assert fields["ct_srv_src"] == str(value)
                if source == "CIC17":
                    rolling_audit["selected_rows_checked"] += 1
                    assert value == counts[key], f"CIC ct_srv_src mismatch at source row {index}"
                restored[(source, index)] = str(value)
        print(f"Recovered {source}: {len(required[source])} source rows", flush=True)
    assert len(restored) == 30581

    def extend(row, value):
        return {**{k: row[k] for k in features18}, "ct_srv_src": value,
                "attack_cat": row["attack_cat"], "label": row["label"]}

    train = [extend(row, restored[(info["source"], int(info["source_data_row"]))])
             for row, info in zip(old_rows, manifest)]
    validation_path = ROOT / "data/evaluation_local/validation_subset.csv"
    validation_raw = read_csv(validation_path)
    validation_old = read_csv(BASE / "validation_samples.csv")
    validation_examples = [json.loads(line) for line in (BASE / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(validation_raw) == len(validation_old) == len(validation_examples) == 795
    validation = []
    for row, old in zip(validation_raw, validation_old):
        fields = csv_reader.row_fields(row)
        assert all(fields[k] == old[k] for k in features18)
        assert (row["label"], row["attack_cat"]) == (old["label"], old["attack_cat"])
        validation.append(extend(old, fields["ct_srv_src"]))

    OUT.mkdir()
    for csv_name, json_name, rows, examples in [
        ("train_samples.csv", "train_19features_reweighted.jsonl", train, old_examples),
        ("validation_samples.csv", "validation.jsonl", validation, validation_examples),
    ]:
        with (OUT / csv_name).open("w", encoding="utf-8", newline="") as csv_file, (OUT / json_name).open("w", encoding="utf-8", newline="") as json_file:
            writer = csv.DictWriter(csv_file, fieldnames=columns)
            writer.writeheader()
            for row, old_example in zip(rows, examples):
                prompt = prompter.build_prompt(csv_reader.row_fields(row))
                extra_line = f"ct_srv_src={row['ct_srv_src']}\n"
                assert prompt.count(extra_line) == 1
                assert prompt.replace(extra_line, "", 1) == old_example["messages"][0]["content"]
                target = {"label": "normal" if row["label"] == "0" else "attack", "type": row["attack_cat"]}
                assert json.loads(old_example["messages"][1]["content"]) == target
                example = {"messages": [{"role": "user", "content": prompt},
                                        {"role": "assistant", "content": old_example["messages"][1]["content"]}]}
                writer.writerow(row)
                json_file.write(json.dumps(example, ensure_ascii=False) + "\n")
    shutil.copyfile(BASE / "sample_manifest.csv", OUT / "sample_manifest.csv")
    shutil.copyfile(BASE / "prompter_snapshot.txt", OUT / "prompter_18features_snapshot.txt")
    shutil.copyfile(ROOT / "prompter.py", OUT / "prompter_snapshot.txt")
    counts = Counter(row["attack_cat"] for row in train)
    assert counts == old_report["class_counts_after"]
    report = {
        "base_dataset": str(BASE.relative_to(ROOT)), "added_feature": "ct_srv_src",
        "features": features18 + ["ct_srv_src"], "training_rows": len(train),
        "unique_source_examples": len(restored), "validation_rows": len(validation),
        "class_counts": dict(counts),
        "source_class_counts": dict(Counter(f"{info['source']}:{row['attack_cat']}" for row, info in zip(train, manifest))),
        "unsw_multipliers": {"DoS": 2, "Exploits": 2, "Backdoor": 2, "Worms": 4},
        "other_unsw_multiplier": 1, "cic17_multiplier": 1,
        "same_sample_order_targets_and_repetitions_as_v1": True,
        "cic_ct_srv_src_rolling_audit": dict(rolling_audit),
        "selected_cic_rolling_mismatches": 0,
        "ct_srv_src_range": {source: [min(int(v) for (s, _), v in restored.items() if s == source), max(int(v) for (s, _), v in restored.items() if s == source)] for source in SOURCES},
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in [*SOURCES.values(), validation_path]},
        "sha256": {name: digest(OUT / name) for name in ["train_19features_reweighted.jsonl", "validation.jsonl", "train_samples.csv", "sample_manifest.csv", "prompter_snapshot.txt"]},
        "recommended_training": {"base_model": "LiquidAI/LFM2.5-350M", "method": "LoRA", "epochs": 3, "optimizer": "adamw_8bit", "seed": 3407},
    }
    (OUT / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
