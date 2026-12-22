"""Audit a partial TON_IoT projection; outputs are NOT approved training data."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "model_report"))
import csv_reader
import prompter

SOURCE = ROOT / "data/TON_IoT/train_test_network.csv"
OUT = ROOT / "data/TON_IoT/conversion_audit"
FEATURES = [line.split("=", 1)[0] for line in prompter.build_body({}).splitlines()]
TARGETS = {"backdoor": "Backdoor", "dos": "DoS"}
NUMERIC = {
    "dur": "duration", "spkts": "src_pkts", "dpkts": "dst_pkts",
    "trans_depth": "http_trans_depth", "response_body_len": "http_response_body_len",
}
MISSING = {"", "-", "nan", "missing"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def feature_rules():
    rules = {}
    for name in FEATURES:
        source, status = "", "unavailable"
        if name in ("proto", "service"):
            source, status = name, "candidate_direct"
            reason = "Same broad meaning; service detector and vocabulary can differ. Preserve '-' as unidentified service."
        elif name in NUMERIC:
            source, status = NUMERIC[name], "candidate_rename"
            reason = "Flow boundaries/direction and extractor configuration require cross-dataset validation."
            if name == "dur":
                reason += " Zeek duration may exclude trailing non-productive TCP packets."
            if name in ("trans_depth", "response_body_len"):
                reason = "HTTP definition is close; join/aggregation across transactions is unverified. Copy only with HTTP evidence; absent-service default zeros are not measured HTTP values."
        elif name == "is_sm_ips_ports":
            source, status = "src_ip,dst_ip,src_port,dst_port", "derived"
            reason = "1 iff both endpoint IPs and ports are equal. Do not emit addresses or port identities into prompts."
        elif name == "state":
            source, status = "conn_state", "not_equivalent"
            reason = "Zeek state vocabulary is not the UNSW/Argus state vocabulary; no verified one-to-one mapping."
        elif name in ("sbytes", "dbytes", "sload", "dload", "smean", "dmean"):
            source, status = "src_bytes,dst_bytes,src_ip_bytes,dst_ip_bytes", "unverified_byte_basis"
            reason = "Payload and IP-byte counts are not verified UNSW transaction-byte equivalents. Do not derive load or mean packet size from an unverified byte basis."
        elif name in ("sloss", "dloss"):
            source = "missed_bytes (rejected)"
            reason = "Content-gap bytes are not directional counts of retransmitted/dropped packets."
        elif name == "ct_ftp_cmd":
            reason = "No FTP command records or matching flow-count aggregation; service=ftp alone is insufficient."
        elif name.startswith("ct_"):
            reason = "Missing UNSW aggregation inputs/algorithm. Subset lacks timestamp and full chronological context; row order is not a valid recent-100-flow window."
            if name == "ct_state_ttl":
                reason = "No TTL values and no equivalent state mapping."
            elif name == "ct_flw_http_mthd":
                reason = "A per-record HTTP method is not the UNSW count of flows with HTTP methods."
        elif name == "is_ftp_login":
            reason = "No FTP authentication result; FTP service alone cannot establish successful login."
        else:
            reason = "No packet-level measurement for this field in the provided CSV."
        rules[name] = {"feature": name, "source": source, "status": status, "reason": reason}
    return rules


def project(row, invalid):
    result = dict.fromkeys(FEATURES, "")
    result["proto"] = row["proto"].strip()
    result["service"] = row["service"].strip()
    http = "http" in row["service"].lower() or row["http_method"].strip().lower() not in MISSING
    for dest, src in NUMERIC.items():
        raw = row[src].strip()
        if raw.lower() in MISSING or (dest in ("trans_depth", "response_body_len") and not http):
            continue
        number = float(raw)
        if not math.isfinite(number) or number < 0 or (dest != "dur" and not number.is_integer()):
            invalid[dest] += 1
            continue
        result[dest] = raw if dest == "dur" else str(int(number))
    endpoints = [row[k].strip() for k in ("src_ip", "dst_ip", "src_port", "dst_port")]
    if all(v.lower() not in MISSING for v in endpoints):
        result["is_sm_ips_ports"] = str(int(endpoints[0] == endpoints[1] and int(endpoints[2]) == int(endpoints[3])))
    return result


def main():
    assert len(FEATURES) == 41 and len(set(FEATURES)) == 41
    protected = [ROOT / "prompter.py", ROOT / "model_report/csv_reader.py", ROOT / "model_report/main.py",
                 ROOT / "data/training_v1/train_samples.csv"]
    before = {str(p): sha256(p) for p in protected}
    OUT.mkdir(parents=True, exist_ok=False)
    rules = feature_rules()
    with (OUT / "feature_mapping.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["feature", "source", "status", "reason"])
        writer.writeheader(); writer.writerows(rules.values())
    counts = Counter(); invalid = Counter(); valid_cells = defaultdict(Counter)
    value_counts = {cat: defaultdict(Counter) for cat in TARGETS}
    groups = defaultdict(Counter); target_groups = defaultdict(Counter)
    examples = []; mismatched = 0
    output = OUT / "partial_41fields_NOT_READY.csv"
    with SOURCE.open(encoding="utf-8-sig", newline="") as src, output.open("w", encoding="utf-8", newline="") as dst, (OUT / "source_rows.csv").open("w", encoding="utf-8", newline="") as provenance:
        writer = csv.DictWriter(dst, fieldnames=FEATURES + ["attack_cat", "label"])
        writer.writeheader()
        manifest = csv.writer(provenance); manifest.writerow(["output_row", "source_data_row", "source_type"])
        emitted = 0
        for index, row in enumerate(csv.DictReader(src), 1):
            cat = row["type"].strip().lower(); counts[cat] += 1
            if (cat == "normal") != (row["label"] == "0"):
                mismatched += 1
                continue
            partial = project(row, invalid)
            fields = csv_reader.row_fields(partial)
            prompt = prompter.build_prompt(fields)
            key = hashlib.sha256(prompt.encode()).hexdigest()
            groups[key][cat] += 1
            if cat not in TARGETS:
                continue
            target_groups[key][cat] += 1
            for feature, value in partial.items():
                if value != "":
                    valid_cells[cat][feature] += 1
                    value_counts[cat][feature][fields[feature]] += 1
            partial.update(attack_cat=TARGETS[cat], label="1")
            writer.writerow(partial); emitted += 1
            manifest.writerow([emitted, index, cat])
            if sum(e["source_type"] == cat for e in examples) < 3:
                examples.append({"source_data_row": index, "source_type": cat, "prompt": prompt})
    # Check all emitted rows using the professor's unchanged reader and formatter.
    checked = Counter()
    for sample in csv_reader.iter_samples(output):
        assert len(sample.fields) == 41
        assert sample.truth_label == "attack" and sample.truth_type in TARGETS
        assert sample.fields["state"] == ""
        checked[sample.truth_type] += 1
    assert checked == Counter({cat: counts[cat] for cat in TARGETS})
    assert all(sha256(Path(path)) == digest for path, digest in before.items())
    conflicts = {k for k in target_groups if len(groups[k]) > 1}
    within_target_conflicts = {k for k in target_groups if len(target_groups[k]) > 1}
    stats = {}
    for cat in TARGETS:
        cat_keys = [k for k in target_groups if cat in target_groups[k]]
        stats[cat] = {
            "rows": counts[cat], "unique_partial_prompts": len(cat_keys),
            "populated_cells_by_feature": dict(valid_cells[cat]),
            "top_values": {f: c.most_common(3) for f, c in value_counts[cat].items()},
            "rows_in_cross_label_groups_all_TON_classes": sum(target_groups[k][cat] for k in cat_keys if k in conflicts),
            "rows_in_backdoor_dos_conflicts": sum(target_groups[k][cat] for k in cat_keys if k in within_target_conflicts),
            "unique_prompts_after_excluding_all_TON_label_conflicts": sum(k not in conflicts for k in cat_keys),
        }
    report = {
        "decision": "NOT_READY_FOR_MIXED_TRAINING: 41 columns are representable but full feature equivalence is not achievable from these CSVs.",
        "source": str(SOURCE), "source_sha256": sha256(SOURCE),
        "source_counts": dict(counts), "output_rows": sum(checked.values()),
        "mapping_status_counts": dict(Counter(r["status"] for r in rules.values())),
        "label_inconsistencies": mismatched, "invalid_numeric_cells": dict(invalid),
        "target_statistics": stats,
        "target_unique_partial_prompts": len(target_groups),
        "conflicting_prompt_groups_backdoor_dos": len(within_target_conflicts),
        "conflicting_prompt_groups_with_any_TON_label": len(conflicts),
        "protected_files_unchanged": before,
        "notes": ["No fabricated zero values for unavailable UNSW features.",
                  "Only backdoor and dos target names are mapped; taxonomy equivalence still requires scenario review.",
                  "Other TON classes are used only to detect projection collisions, not assigned UNSW labels.",
                  "Candidates are not deduplicated, sampled, mixed, or approved for training.",
                  "HTTP defaults without HTTP evidence remain unavailable.",
                  "Protocol/service vocabulary and flow segmentation differences remain even for candidate fields."],
        "references": ["Network Features-Description.xlsx", "AI_CYBER_PUBLIC_FOLDER/NUSW-NB15_features.csv",
                       "https://docs.zeek.org/en/current/scripts/base/protocols/conn/main.zeek.html",
                       "https://docs.zeek.org/en/current/scripts/base/protocols/http/main.zeek.html"],
    }
    (OUT / "conversion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "prompt_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
