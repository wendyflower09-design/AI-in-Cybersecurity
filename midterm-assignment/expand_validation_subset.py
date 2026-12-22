"""Extend the existing validation subset, preserving every previously selected row."""
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/evaluation_expanded_v1"
sys.path.insert(0, str(ROOT / "model_report"))
import csv_reader
import prompter


def main():
    original = ROOT / "data/evaluation_local/validation_subset.csv"
    source = ROOT / "data/splits_v1/validation.csv"
    with original.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        old_rows = list(reader)
    key = lambda row: tuple(row[h] for h in headers)
    pending = Counter(key(row) for row in old_rows)
    groups = defaultdict(list)
    remaining = defaultdict(list)
    source_counts = Counter()
    for row in old_rows:
        groups[row["attack_cat"]].append(row)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            source_counts[row["attack_cat"]] += 1
            row_key = key(row)
            if pending[row_key]:
                pending[row_key] -= 1
            else:
                remaining[row["attack_cat"]].append(row)
    assert not +pending, "Original subset contains rows outside validation split"
    rng = random.Random(42)
    selected = []
    for category in sorted(source_counts):
        old = groups[category]
        extra = rng.sample(remaining[category], min(1000, source_counts[category]) - len(old))
        selected.extend((row, "original_795") for row in old)
        selected.extend((row, "new") for row in extra)
    rng.shuffle(selected)
    train_path = ROOT / "data/training_18features_cic17_v1/train.jsonl"
    training_prompts = {json.loads(line)["messages"][0]["content"]
                        for line in train_path.read_text(encoding="utf-8").splitlines()}
    prompts = [prompter.build_prompt(csv_reader.row_fields(row)) for row, _ in selected]
    overlaps = len(set(prompts) & training_prompts)
    assert overlaps == 0, "Selected validation inputs overlap training prompts"
    OUT.mkdir()
    with (OUT / "validation_subset.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(row for row, _ in selected)
    with (OUT / "sample_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "cohort", "attack_cat", "prompt_sha256"])
        for i, ((row, cohort), prompt) in enumerate(zip(selected, prompts), 1):
            writer.writerow([i, cohort, row["attack_cat"], hashlib.sha256(prompt.encode()).hexdigest()])
    report = {
        "source": str(source.relative_to(ROOT)), "seed": 42, "per_class_cap": 1000,
        "rows": len(selected), "original_rows_retained": len(old_rows),
        "new_rows": len(selected) - len(old_rows),
        "class_counts": dict(Counter(row["attack_cat"] for row, _ in selected)),
        "unique_prompts": len(set(prompts)), "training_prompt_overlaps": overlaps,
        "test_split_read": False,
        "note": "Stratified capped validation sample, not natural traffic prevalence. Rare categories cannot grow beyond the available validation rows.",
        "sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in [source, original, ROOT / "prompter.py", OUT / "validation_subset.csv"]},
    }
    (OUT / "sampling_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
