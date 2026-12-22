"""Keep all training attacks and expand Normal to 36,104, retaining v1 samples."""
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
from collections import Counter

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/splits_v1/train_pool.csv"
BASELINE = ROOT / "data/training_v1"
OUTPUT = ROOT / "data/training_97k_41features"
SEED = 42
NORMAL_TARGET = 36104


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    baseline_report = json.loads((BASELINE / "training_report.json").read_text())
    source_hash = sha256(SOURCE)
    assert source_hash == baseline_report["source_split_hashes"]["train_pool"]
    with (BASELINE / "sample_manifest.csv").open(newline="", encoding="utf-8") as stream:
        original_ids = {int(row["train_pool_data_row"]) for row in csv.DictReader(stream)}

    rng = random.Random(SEED)
    selected, candidates = [], []
    source_counts = Counter()
    additional_normal = NORMAL_TARGET - baseline_report["selected_counts"]["Normal"]
    eligible_seen = 0
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        for index, row in enumerate(reader, 1):
            source_counts[row["attack_cat"]] += 1
            item = (index, row)
            if row["attack_cat"] != "Normal" or index in original_ids:
                selected.append(item)
            else:
                eligible_seen += 1
                if len(candidates) < additional_normal:
                    candidates.append(item)
                else:
                    slot = rng.randrange(eligible_seen)
                    if slot < additional_normal:
                        candidates[slot] = item

    selected.extend(candidates)
    rng.shuffle(selected)
    counts = Counter(row["attack_cat"] for _, row in selected)
    selected_ids = {index for index, _ in selected}
    assert original_ids <= selected_ids
    assert len(selected_ids) == len(selected)
    assert counts["Normal"] == NORMAL_TARGET
    assert all(counts[k] == v for k, v in source_counts.items() if k != "Normal")

    OUTPUT.mkdir(parents=True, exist_ok=False)
    with (OUTPUT / "train_samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(row for _, row in selected)
    with (OUTPUT / "sample_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["training_row", "train_pool_data_row", "attack_cat"])
        writer.writerows((i, index, row["attack_cat"]) for i, (index, row) in enumerate(selected, 1))
    shutil.copyfile(ROOT / "prompter.py", OUTPUT / "prompter_snapshot.py")
    report = {
        "source": str(SOURCE), "source_sha256": source_hash, "seed": SEED,
        "method": "All training attacks; retain baseline Normal; uniform reservoir sampling of additional Normal without replacement; shuffle",
        "source_counts": dict(source_counts), "selected_counts": dict(counts),
        "total_selected": len(selected), "baseline_rows_retained": len(original_ids),
        "additional_normal": additional_normal,
        "normal_fraction": counts["Normal"] / len(selected),
        "prompter_sha256": sha256(ROOT / "prompter.py"),
        "samples_sha256": sha256(OUTPUT / "train_samples.csv"),
    }
    (OUTPUT / "sampling_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
