"""Clean the four raw UNSW-NB15 CSVs without changing assignment tooling.

Python 3.7+, standard library only. Run from any directory:
    python prepare_data.py
This does not split, sample, balance, or generate training prompts.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import zipfile
from collections import Counter


FEATURES = """proto state service dur spkts dpkts sbytes dbytes sttl dttl
sload dload sloss dloss sinpkt dinpkt sjit djit swin dwin stcpb dtcpb tcprtt
synack ackdat smean dmean trans_depth response_body_len is_sm_ips_ports
ct_state_ttl ct_flw_http_mthd is_ftp_login ct_ftp_cmd ct_srv_src ct_srv_dst
ct_dst_ltm ct_src_ltm ct_src_dport_ltm ct_dst_sport_ltm ct_dst_src_ltm""".split()
STRINGS = {"proto", "state", "service"}
FLOATS = {"dur", "sload", "dload", "sinpkt", "dinpkt", "sjit", "djit",
          "tcprtt", "synack", "ackdat"}
ALIASES = {"sintpkt": "sinpkt", "dintpkt": "dinpkt", "smeansz": "smean",
           "dmeansz": "dmean", "res_bdy_len": "response_body_len"}
CATEGORIES = {s.lower(): s for s in (
    "Normal", "Fuzzers", "Analysis", "Backdoor", "DoS", "Exploits",
    "Generic", "Reconnaissance", "Shellcode", "Worms")}
CATEGORIES.update({"backdoors": "Backdoor", "worm": "Worms",
                   "fuzzer": "Fuzzers", "exploit": "Exploits"})


def clean_row(row, headers):
    if len(row) != len(headers):
        raise ValueError("wrong_column_count")
    source = dict(zip(headers, (v.strip() for v in row)))
    label = source["label"]
    if label not in ("0", "1"):
        raise ValueError("invalid_label")
    raw_category = source["attack_cat"].lower()
    category = CATEGORIES.get(raw_category)
    if label == "0" and not raw_category:
        category = "Normal"
    if category is None:
        raise ValueError("unknown_category")
    if (label == "0") != (category == "Normal"):
        raise ValueError("label_category_disagreement")
    values, signature, missing = [], [], []
    for col in FEATURES:
        value = source[col]
        if col in STRINGS:
            values.append(value)
            signature.append(value)
            if not value:
                missing.append(col)
            continue
        if value.lower() in ("", "nan", "missing"):
            values.append("")
            signature.append("missing")
            missing.append(col)
            continue
        try:
            number = float(value)
        except ValueError:
            raise ValueError("invalid_numeric:" + col)
        if not math.isfinite(number):
            raise ValueError("nonfinite_numeric:" + col)
        if col in FLOATS:
            # Keep source precision in CSV; deduplicate as model_report sees it.
            values.append(value)
            signature.append(format(number, "g"))
        else:
            if not number.is_integer():
                raise ValueError("noninteger_numeric:" + col)
            values.append(str(int(number)))
            signature.append(str(int(number)))
    digest = hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()
    return values + [category, label], digest, missing


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=root / "AI_CYBER_PUBLIC_FOLDER.zip")
    parser.add_argument("--out-dir", type=Path, default=root / "data" / "processed")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "unsw_nb15_clean.csv"
    report_path = args.out_dir / "preparation_report.json"
    if output.exists() or report_path.exists():
        parser.error("Output already exists. Use a new --out-dir to preserve the previous run.")
    counts, rejected, missing_counts, valid_categories = Counter(), Counter(), Counter(), Counter()
    per_file = {}
    # Disk-backed index avoids loading millions of full rows into memory.
    with tempfile.TemporaryDirectory(prefix="unsw_prepare_", dir=str(args.out_dir)) as temp:
        db = sqlite3.connect(str(Path(temp) / "index.sqlite"))
        db.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY, target TEXT, conflict INTEGER DEFAULT 0) WITHOUT ROWID")
        stage_path = Path(temp) / "unique.csv"
        with zipfile.ZipFile(args.archive) as archive, stage_path.open("w", encoding="utf-8", newline="") as stage:
            metadata = [n for n in archive.namelist() if n.endswith("features.csv")]
            if len(metadata) != 1:
                raise ValueError("Expected exactly one features.csv in archive")
            with archive.open(metadata[0]) as stream:
                feature_rows = list(csv.reader(io.TextIOWrapper(stream, encoding="cp1252")))
            headers = [r[1].strip().lower().replace(" ", "") for r in feature_rows[1:] if r]
            headers = [ALIASES.get(h, h) for h in headers]
            if len(headers) != 49 or len(set(headers)) != 49:
                raise ValueError("Unexpected feature metadata schema")
            if not set(FEATURES + ["attack_cat", "label"]).issubset(headers):
                raise ValueError("Missing required columns")
            writer = csv.writer(stage)
            for part in range(1, 5):
                matches = [n for n in archive.namelist() if n.split("/")[-1] == "UNSW-NB15_{}.csv".format(part)]
                if len(matches) != 1:
                    raise ValueError("Missing or ambiguous CSV part {}".format(part))
                name = matches[0]
                file_count = 0
                with archive.open(name) as stream:
                    for line, row in enumerate(csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")), 1):
                        file_count += 1
                        counts["input_rows"] += 1
                        try:
                            values, digest, missing = clean_row(row, headers)
                        except ValueError as error:
                            rejected[str(error)] += 1
                            continue
                        counts["valid_rows_before_dedup"] += 1
                        valid_categories[values[-2]] += 1
                        missing_counts.update(missing)
                        target = values[-2] + ":" + values[-1]
                        result = db.execute("INSERT OR IGNORE INTO seen(digest,target) VALUES (?,?)", (digest, target))
                        if result.rowcount:
                            writer.writerow([digest] + values)
                        else:
                            counts["duplicate_feature_rows"] += 1
                            db.execute("UPDATE seen SET conflict=1 WHERE digest=? AND target<>?", (digest, target))
                db.commit()
                per_file[name] = file_count
                print("Scanned {}: {:,} rows".format(name, file_count), flush=True)
        conflicts = {r[0] for r in db.execute("SELECT digest FROM seen WHERE conflict=1")}
        db.close()
        final_categories = Counter()
        with stage_path.open(encoding="utf-8", newline="") as stage, output.open("w", encoding="utf-8", newline="") as final:
            writer = csv.writer(final)
            writer.writerow(FEATURES + ["attack_cat", "label"])
            for row in csv.reader(stage):
                if row[0] not in conflicts:
                    writer.writerow(row[1:])
                    final_categories[row[-2]] += 1
    report = {
        "archive": str(args.archive.resolve()), "output": str(output.resolve()),
        "source_rows_by_file": per_file, "counts": dict(counts),
        "rejected_rows_by_reason": dict(rejected),
        "missing_cells_in_valid_input": dict(missing_counts),
        "categories_before_dedup": dict(valid_categories),
        "conflicting_feature_groups_removed": len(conflicts),
        "output_rows": sum(final_categories.values()),
        "categories_after_dedup": dict(final_categories),
        "notes": [
            "Only the four raw CSV parts were used; the teacher 30k subset was not appended.",
            "Identity and timestamp columns were removed, as in model_report.",
            "rate is absent in the raw schema; it was NOT invented or filled with zero.",
            "Blank category with label=0 was mapped to Normal; spelling variants were canonicalized.",
            "Blank numeric cells remain empty, interpreted as missing by model_report; no imputation.",
            "Deduplication uses all available model-visible features, with model_report numeric formatting.",
            "All feature groups with conflicting targets were excluded, including the first occurrence.",
            "No splitting, balancing, sampling, or model training has been performed."
        ]}
    assert counts["input_rows"] == counts["valid_rows_before_dedup"] + sum(rejected.values())
    assert report["output_rows"] == counts["valid_rows_before_dedup"] - counts["duplicate_feature_rows"] - len(conflicts)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output_rows": report["output_rows"], "categories": dict(final_categories),
                      "report": str(report_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
