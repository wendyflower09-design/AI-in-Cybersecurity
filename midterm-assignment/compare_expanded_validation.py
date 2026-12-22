"""Compare two unchanged professor-runner reports on the same expanded validation set."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/evaluation_expanded_v1"
sys.path.insert(0, str(ROOT / "model_report"))
import metrics
import csv_reader
import prompter


def read_sheet(path, name):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = workbook[name].iter_rows(values_only=True)
    headers = next(rows)
    result = [dict(zip(headers, row)) for row in rows]
    workbook.close()
    return result


def strict_valid(raw):
    try:
        obj = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return False
    return (isinstance(obj, dict) and set(obj) == {"label", "type"}
            and isinstance(obj["label"], str) and isinstance(obj["type"], str)
            and obj["label"] in {"normal", "attack"}
            and obj["type"] in csv_reader.SCHEMA_TITLE.values()
            and ((obj["label"] == "normal") == (obj["type"] == "Normal")))


def scores(rows):
    return {
        "rows": len(rows),
        "parse_failures": sum(not r["parsed_ok"] for r in rows),
        "strict_schema_valid": sum(strict_valid(r["raw_output"]) for r in rows),
        "binary": metrics.score([r["truth_label"] for r in rows], [r["pred_label"] for r in rows]),
        "multiclass": metrics.score([r["truth_type"] for r in rows], [r["pred_type"] for r in rows]),
    }


def main():
    with (OUT / "sample_manifest.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    with (OUT / "validation_subset.csv").open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    all_rows = {}
    summary = {"sampling": json.loads((OUT / "sampling_report.json").read_text()), "models": {}}
    for version in ["v1", "v2"]:
        path = OUT / f"results_{version}.xlsx"
        rows = read_sheet(path, "Results")
        prompts = read_sheet(path, "Prompts")
        assert len(rows) == len(prompts) == len(manifest) == len(samples)
        for i, (row, prompt, info, sample) in enumerate(zip(rows, prompts, manifest, samples), 1):
            assert row["row"] == prompt["row"] == int(info["row"]) == i
            expected_prompt = prompter.build_prompt(csv_reader.row_fields(sample))
            assert prompt["prompt_sent"] == expected_prompt
            assert hashlib.sha256(expected_prompt.encode()).hexdigest() == info["prompt_sha256"]
            assert (row["truth_label"], row["truth_type"]) == csv_reader.truth_from_row(sample)
        result = {"all": scores(rows)}
        for cohort in ["original_795", "new"]:
            result[cohort] = scores([row for row, info in zip(rows, manifest) if info["cohort"] == cohort])
        result["inference_seconds"] = round(sum(r["elapsed_sec"] for r in rows), 3)
        suffix = "" if version == "v1" else "_v2"
        model_path = ROOT / f"models/LFM2.5-350M.18features_reweighted{suffix}.F16.gguf"
        result["model"] = str(model_path.relative_to(ROOT))
        with model_path.open("rb") as stream:
            result["model_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        old_path = ROOT / f"data/validation_18features_reweighted{suffix}.xlsx"
        old = read_sheet(old_path, "Results")
        signature = lambda r: (r["truth_label"], r["truth_type"], r["pred_label"], r["pred_type"], r["parsed_ok"])
        result["original_prediction_counts_match_prior_report"] = (
            Counter(signature(r) for r in old)
            == Counter(signature(r) for r, info in zip(rows, manifest) if info["cohort"] == "original_795"))
        summary["models"][version] = result
        all_rows[version] = rows
    paired = Counter()
    disagreements = []
    for left, right, info in zip(all_rows["v1"], all_rows["v2"], manifest):
        paired[f"v1_{'correct' if left['type_correct'] else 'wrong'}_v2_{'correct' if right['type_correct'] else 'wrong'}"] += 1
        if left["pred_type"] != right["pred_type"]:
            disagreements.append([left["row"], info["cohort"], left["truth_type"], left["pred_type"], right["pred_type"]])
    summary["paired_multiclass"] = dict(paired)
    summary["note"] = "The new cohort has ground-truth samples from only seven classes; all Analysis, Backdoor, and Worms validation rows were already in the original 795. Professor metrics.score averages over the union of true and predicted classes, so predictions of absent classes can also enter the macro average. Compare models within each cohort, not macro F1 across cohorts. Identical prompts may occur more than once."
    with (OUT / "prediction_changes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "cohort", "truth_type", "v1_prediction", "v2_prediction"])
        writer.writerows(disagreements)
    with (OUT / "confusion_matrices.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "truth_type", "pred_type", "count"])
        for version, rows in all_rows.items():
            for (truth, prediction), count in sorted(Counter((r["truth_type"], r["pred_type"]) for r in rows).items()):
                writer.writerow([version, truth, prediction, count])
    (OUT / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = ["# Expanded validation comparison", "",
            "Both models were evaluated using the unchanged professor model_report/main.py, on the same 5,456 rows. The original 795 rows were retained; 4,661 rows were added. The independent test split was not used.", "",
            "| Model | Rows | Binary accuracy | Multiclass accuracy | Multiclass macro F1 | Parse failures | Strict JSON valid |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for version, result in summary["models"].items():
        score = result["all"]
        text.append(f"| {version} | {score['rows']} | {score['binary']['accuracy']:.4f} | {score['multiclass']['accuracy']:.4f} | {score['multiclass']['macro_f1']:.4f} | {score['parse_failures']} | {score['strict_schema_valid']} |")
    text += ["", "| Class | Support | v1 correct | v2 correct | v1 F1 | v2 F1 |", "|---|---:|---:|---:|---:|---:|"]
    left = summary["models"]["v1"]["all"]["multiclass"]["per_class"]
    right = summary["models"]["v2"]["all"]["multiclass"]["per_class"]
    for category in sorted(set(left) | set(right)):
        a, b = left.get(category, {}), right.get(category, {})
        text.append(f"| {category} | {a.get('support', b.get('support', 0))} | {a.get('correct', 0)} | {b.get('correct', 0)} | {a.get('f1', 0):.4f} | {b.get('f1', 0):.4f} |")
    text += ["", "| Cohort | Model | Rows | Multiclass accuracy | Multiclass macro F1 |", "|---|---|---:|---:|---:|"]
    for cohort in ["original_795", "new"]:
        for version, result in summary["models"].items():
            score = result[cohort]
            text.append(f"| {cohort} | {version} | {score['rows']} | {score['multiclass']['accuracy']:.4f} | {score['multiclass']['macro_f1']:.4f} |")
    text += ["", summary["note"], "", "This capped sample is not the natural class distribution. Overall accuracy and precision should be compared between models on the same set, not directly against the old 795-row distribution.", "",
             "## Reproduce", "", "Run from the project root with the existing virtual environment:", "", "```powershell", "$env:PYTHONPATH = (Get-Location).Path"]
    for version, result in summary["models"].items():
        text.append(f"python model_report/main.py --model {result['model']} --csv data/evaluation_expanded_v1/validation_subset.csv --out data/evaluation_expanded_v1/results_{version}.xlsx")
    text += ["python compare_expanded_validation.py", "```", ""]
    (OUT / "COMPARISON.md").write_text("\n".join(text), encoding="utf-8")
    for version, result in summary["models"].items():
        print(version, json.dumps({cohort: {"accuracy": result[cohort]["multiclass"]["accuracy"], "macro_f1": result[cohort]["multiclass"]["macro_f1"], "parse_failures": result[cohort]["parse_failures"], "strict_valid": result[cohort]["strict_schema_valid"]} for cohort in ["all", "original_795", "new"]}))
    print("paired:", dict(paired))


if __name__ == "__main__":
    main()
