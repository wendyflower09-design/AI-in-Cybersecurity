"""Run the unchanged model_report on a class-covered validation subset."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import prompter
sys.path.insert(0, str(ROOT / "model_report"))
import csv_reader
import main as model_report
import metrics
import openpyxl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/LFM2.5-350M.F16.gguf")
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/evaluation_step30")
    args = parser.parse_args()
    rng = random.Random(42)
    groups = {category: [] for category in csv_reader.SCHEMA_TITLE.values()}
    with (ROOT / "data/splits_v1/validation.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        for row in reader:
            groups[row["attack_cat"]].append(row)
    selected = [row for group in groups.values()
                for row in rng.sample(group, min(args.per_class, len(group)))]
    rng.shuffle(selected)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    subset = args.out_dir / "validation_subset.csv"
    with subset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(selected)
    del groups
    counts = Counter(row["attack_cat"] for row in selected)
    print("Validation subset: " + json.dumps(dict(counts)), flush=True)
    output = args.out_dir / "results.xlsx"
    model_report.run(argparse.Namespace(
        model=args.model, csv=subset, out=output, rows=None,
        shuffle=False, seed=42, max_new_tokens=64, temperature=0.0,
        n_ctx=4096, n_gpu_layers=0, no_warmup=False,
    ))

    workbook = openpyxl.load_workbook(output, read_only=True, data_only=True)
    rows = workbook["Results"].iter_rows(values_only=True)
    columns = next(rows)
    results = [dict(zip(columns, row)) for row in rows]
    workbook.close()
    strict_valid = 0
    allowed_types = set(csv_reader.SCHEMA_TITLE)
    for row in results:
        try:
            prediction = json.loads(row["raw_output"] or "")
        except json.JSONDecodeError:
            continue
        if not isinstance(prediction, dict) or set(prediction) != {"label", "type"}:
            continue
        label = str(prediction["label"]).strip().lower()
        category = str(prediction["type"]).strip().lower()
        strict_valid += (label in {"normal", "attack"} and category in allowed_types
                         and ((label == "normal") == (category == "normal")))
    summary = {
        "model": str(args.model), "rows": len(results), "seed": 42,
        "evaluation": "validation subset, at most 100 per class by default; not the natural class distribution",
        "class_counts": dict(counts), "strict_schema_valid": strict_valid,
        "strict_schema_valid_fraction": strict_valid / len(results),
        "predicted_type_counts": dict(Counter(row["pred_type"] for row in results)),
        "binary": metrics.score([r["truth_label"] for r in results], [r["pred_label"] for r in results]),
        "multiclass": metrics.score([r["truth_type"] for r in results], [r["pred_type"] for r in results]),
        "elapsed_inference_seconds": round(sum(r["elapsed_sec"] for r in results), 2),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Summary saved: " + str(args.out_dir / "summary.json"), flush=True)


if __name__ == "__main__":
    main()
