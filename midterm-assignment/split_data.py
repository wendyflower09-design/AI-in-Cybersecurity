"""Create reproducible, category-stratified, prompt-grouped 80/10/10 CSVs.

Run with the project's Python 3.10+ environment. Uses standard library only;
does not modify prompter.py or the course evaluation tools.
"""
import argparse
from array import array
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model_report"))
import csv_reader
import prompter

CATEGORIES = list(csv_reader.SCHEMA_TITLE.values())
SPLITS = ("train_pool", "validation", "test")
RATIOS = (0.8, 0.1, 0.1)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assign_groups(group_counts, totals, seed):
    """Greedily balance category row counts while keeping prompt groups intact.

    Large groups first; seeded shuffling breaks equal-size ordering. Single-row
    groups can subsequently fill small gaps. Exact ratios may be impossible
    with indivisible groups, so report actual counts rather than dropping rows.
    """
    rng = random.Random(seed)
    order = list(range(len(group_counts[0])))
    rng.shuffle(order)
    order.sort(key=lambda g: -sum(column[g] for column in group_counts))
    assigned = bytearray(len(order))
    actual = [[0] * len(totals) for _ in SPLITS]
    targets = [[ratio * total for total in totals] for ratio in RATIOS]
    for group in order:
        members = [(c, column[group]) for c, column in enumerate(group_counts) if column[group]]
        # Change in category-normalized squared error, omitting a constant
        # common to all splits. No labels are supplied to the model.
        scores = [sum((2 * actual[s][c] * n + n * n) / max(targets[s][c], 1)
                      for c, n in members) for s in range(3)]
        split = min(range(3), key=lambda s: scores[s])
        assigned[group] = split
        for category, count in members:
            actual[split][category] += count
    return assigned, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/unsw_nb15_clean.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/splits_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("Output directory already exists. Use a new --out-dir; existing splits are preserved.")

    hashes_before = {"input": file_hash(args.input), "prompter": file_hash(ROOT / "prompter.py"),
                     "csv_reader": file_hash(ROOT / "model_report/csv_reader.py")}
    category_index = {category: i for i, category in enumerate(CATEGORIES)}
    group_lookup = {}
    group_counts = [array("I") for _ in CATEGORIES]
    row_groups = array("I")
    totals = [0] * len(CATEGORIES)
    print("Indexing actual prompts using the unmodified csv_reader and prompter...", flush=True)
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        for number, row in enumerate(reader, 1):
            label, category = csv_reader.truth_from_row(row)
            if label == "unknown" or category not in csv_reader.SCHEMA_TITLE:
                raise ValueError("Invalid target on input row {}".format(number))
            c = category_index[csv_reader.SCHEMA_TITLE[category]]
            if (label == "normal") != (category == "normal"):
                raise ValueError("Inconsistent target on row {}".format(number))
            prompt = prompter.build_prompt(csv_reader.row_fields(row))
            digest = hashlib.sha256(prompt.encode("utf-8")).digest()
            group = group_lookup.get(digest)
            if group is None:
                group = len(group_lookup)
                group_lookup[digest] = group
                for column in group_counts:
                    column.append(0)
            group_counts[c][group] += 1
            row_groups.append(group)
            totals[c] += 1
            if number % 500000 == 0:
                print("Indexed {:,} rows".format(number), flush=True)
    if not row_groups or any(total < 3 for total in totals):
        raise ValueError("Each category must have at least three input rows")
    print("Assigning whole prompt groups to splits...", flush=True)
    assignments, expected_counts = assign_groups(group_counts, totals, args.seed)
    mixed_groups = sum(sum(column[g] > 0 for column in group_counts) > 1 for g in range(len(assignments)))
    prompt_groups = len(group_lookup)
    del group_counts, group_lookup
    args.out_dir.mkdir(parents=True)
    actual_counts = [Counter() for _ in SPLITS]
    handles = []
    try:
        for name in SPLITS:
            handles.append((args.out_dir / (name + ".csv")).open("w", encoding="utf-8", newline=""))
        writers = [csv.DictWriter(handle, fieldnames=headers) for handle in handles]
        for writer in writers:
            writer.writeheader()
        with args.input.open(encoding="utf-8-sig", newline="") as stream:
            count = 0
            for count, row in enumerate(csv.DictReader(stream), 1):
                split = assignments[row_groups[count - 1]]
                writers[split].writerow(row)
                actual_counts[split][row["attack_cat"]] += 1
            assert count == len(row_groups)
    finally:
        for handle in handles:
            handle.close()
    assert hashes_before == {"input": file_hash(args.input), "prompter": file_hash(ROOT / "prompter.py"),
                             "csv_reader": file_hash(ROOT / "model_report/csv_reader.py")}
    for s in range(3):
        assert [actual_counts[s][c] for c in CATEGORIES] == expected_counts[s]
        assert all(actual_counts[s][c] > 0 for c in CATEGORIES)
    assert sum(sum(c.values()) for c in actual_counts) == sum(totals)
    report = {
        "seed": args.seed, "input": str(args.input.resolve()), "source_hashes": hashes_before,
        "target_ratios": dict(zip(SPLITS, RATIOS)), "input_rows": sum(totals),
        "unique_prompt_groups": prompt_groups,
        "extra_rows_sharing_a_prompt": len(row_groups) - prompt_groups,
        "mixed_target_prompt_groups": mixed_groups,
        "method": "Seeded largest-group-first assignment minimizing category-normalized squared count error; identical prompts are indivisible groups.",
        "categories": {c: {"total": totals[i], **{name: actual_counts[s][c] for s, name in enumerate(SPLITS)}} for i, c in enumerate(CATEGORIES)},
        "splits": {name: {"rows": sum(actual_counts[s].values()),
                           "fraction": sum(actual_counts[s].values()) / sum(totals),
                           "sha256": file_hash(args.out_dir / (name + ".csv"))} for s, name in enumerate(SPLITS)},
        "notes": [
            "All input rows retained exactly once, with original feature columns and targets.",
            "No resampling, balancing, training-sample selection or training-file generation.",
            "Same prompt cannot cross split boundaries; mixed-target groups are retained together, not relabeled.",
            "Ratios are approximate when identical-prompt groups cannot be divided.",
            "This is not a temporal holdout: correlated flows may remain across splits.",
            "If feature selection or numeric formatting changes, audit overlap again before training.",
            "Training CSV rows retain source order; shuffle training examples when preparing/using training data."
        ]}
    (args.out_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"splits": report["splits"], "categories": report["categories"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
