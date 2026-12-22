"""Repeat selected UNSW training examples; preserve all original inputs/targets."""
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data/training_18features_cic17_v1"
OUT = ROOT / "data/training_18features_reweighted_v1"
MULTIPLIERS = {"DoS": 2, "Exploits": 2, "Backdoor": 2, "Worms": 4}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--dos-extra-fraction", type=float, default=1.0,
                        help="Fraction of UNSW DoS samples receiving a second copy (0 to 1).")
    args = parser.parse_args()
    if not 0 <= args.dos_extra_fraction <= 1:
        parser.error("--dos-extra-fraction must be between 0 and 1")
    out = args.out_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    assert (ROOT / "prompter.py").read_bytes() == (BASE / "prompter_snapshot.txt").read_bytes()
    samples = read_csv(BASE / "train_samples.csv")
    sources = read_csv(BASE / "sample_manifest.csv")
    examples = (BASE / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(samples) == len(sources) == len(examples)
    dos_indices = [i for i, (row, source) in enumerate(zip(samples, sources), 1)
                   if row["attack_cat"] == "DoS" and source["source"] == "UNSW"]
    repeated_dos = set(random.Random(42).sample(
        dos_indices, round(len(dos_indices) * args.dos_extra_fraction)))
    expanded = []
    for index, (row, source, example) in enumerate(zip(samples, sources, examples), 1):
        assert int(source["training_row"]) == index
        target = json.loads(json.loads(example)["messages"][1]["content"])
        assert target == {"label": "normal" if row["label"] == "0" else "attack", "type": row["attack_cat"]}
        repeats = MULTIPLIERS.get(row["attack_cat"], 1) if source["source"] == "UNSW" else 1
        if source["source"] == "UNSW" and row["attack_cat"] == "DoS":
            repeats = 1 + int(index in repeated_dos)
        for copy_number in range(1, repeats + 1):
            expanded.append((index, copy_number, repeats))
    random.Random(42).shuffle(expanded)
    out.mkdir()
    with (out / "train_samples.csv").open("w", newline="", encoding="utf-8") as csv_file, (out / "train_18features_reweighted.jsonl").open("w", encoding="utf-8", newline="") as json_file, (out / "sample_manifest.csv").open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(samples[0]))
        writer.writeheader()
        manifest = csv.DictWriter(manifest_file, fieldnames=["training_row", "base_training_row", "source", "source_data_row", "attack_cat", "copy_number", "total_copies"])
        manifest.writeheader()
        for training_row, (base_row, copy_number, repeats) in enumerate(expanded, 1):
            row, source = samples[base_row - 1], sources[base_row - 1]
            writer.writerow(row)
            json_file.write(examples[base_row - 1] + "\n")
            manifest.writerow({"training_row": training_row, "base_training_row": base_row, "source": source["source"], "source_data_row": source["source_data_row"], "attack_cat": row["attack_cat"], "copy_number": copy_number, "total_copies": repeats})
    shutil.copyfile(BASE / "validation.jsonl", out / "validation.jsonl")
    shutil.copyfile(BASE / "validation_samples.csv", out / "validation_samples.csv")
    shutil.copyfile(BASE / "prompter_snapshot.txt", out / "prompter_snapshot.txt")
    counts = Counter(samples[i - 1]["attack_cat"] for i, _, _ in expanded)
    report = {
        "base_dataset": str(BASE.relative_to(ROOT)),
        "unique_samples": len(samples),
        "training_records_after_repetition": len(expanded),
        "extra_repeated_records": len(expanded) - len(samples),
        "class_counts_before": dict(Counter(r["attack_cat"] for r in samples)),
        "class_counts_after": dict(counts),
        "unsw_multipliers": {**MULTIPLIERS, "DoS": 1 + len(repeated_dos) / len(dos_indices)},
        "unsw_dos_original_records": len(dos_indices),
        "unsw_dos_extra_copies": len(repeated_dos),
        "dos_extra_fraction_requested": args.dos_extra_fraction,
        "other_unsw_multiplier": 1,
        "cic17_multiplier": 1,
        "shuffle_seed": 42,
        "recommended_training_seed_matching_previous_run": 3407,
        "previous_saved_optimizer": "adamw_8bit",
        "recommended_optimizer_for_current_nvidia_run": "adamw_8bit",
        "validation_unchanged": True,
        "note": "Repetition changes sampling weight and the number of optimizer steps per epoch; it does not create independent observations. No Edge-IIoTset or simulated WormDatasets examples are included.",
        "sha256": {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in ["train_18features_reweighted.jsonl", "train_samples.csv", "validation.jsonl", "prompter_snapshot.txt"]},
    }
    (out / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
