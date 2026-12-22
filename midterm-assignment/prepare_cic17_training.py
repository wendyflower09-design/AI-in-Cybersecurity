"""Sample CIC17 DoS/normal flows and combine with the original UNSW sample."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/training_18features_cic17_v1"
BASE = ROOT / "data/training_v1/train_samples.csv"
CIC = ROOT / "data/dataset_candidates/mixed_source_v2/CIC17_Pcap_UNSW_features.csv"
FEATURES = "proto service state dur spkts dpkts sbytes dbytes sttl dttl sload dload tcprtt synack ackdat ct_srv_dst ct_dst_src_ltm ct_state_ttl".split()
FLOATS = {"dur", "sload", "dload", "tcprtt", "synack", "ackdat"}
DOS = ("DoS Hulk", "DoS GoldenEye", "DoS Slowhttptest", "DoS slowloris")
CAPS = {**dict.fromkeys(DOS, 1000), "BENIGN": 2400}
SEED = 42


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        yield from enumerate(csv.DictReader(f), 1)


def fields_and_key(row):
    fields = {}
    for name in FEATURES:
        value = row[name].strip()
        if name not in FEATURES[:3]:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("Nonfinite feature")
            value = format(number, "g") if name in FLOATS else str(int(number))
        fields[name] = value
    key = hashlib.sha256("\x1f".join(fields.values()).encode()).digest()
    return fields, key


def quality_issue(row):
    """Require actual finite TCP features; never impute missing values."""
    try:
        values = {k: float(row[k]) for k in FEATURES[3:]}
    except ValueError:
        return "missing_or_nonnumeric"
    if any(not math.isfinite(v) or v < 0 for v in values.values()):
        return "nonfinite_or_negative"
    if row["proto"] != "tcp" or not row["state"].strip() or not row["service"].strip():
        return "not_tcp_or_missing_category"
    if row["label"] != ("0" if row["category"] == "BENIGN" else "1"):
        return "label_inconsistent"
    if any(v != int(v) for k, v in values.items() if k not in FLOATS):
        return "noninteger_counter"
    if any(values[k] > 255 for k in ("sttl", "dttl")):
        return "invalid_ttl"
    if values["spkts"] + values["dpkts"] == 0:
        return "no_packets"
    for prefix, ttl in (("s", "sttl"), ("d", "dttl")):
        if values[prefix + "pkts"] == 0:
            if values[prefix + "bytes"] != 0 or values[prefix + "load"] != 0:
                return "direction_inconsistent"
        elif values[ttl] == 0:
            return "missing_observed_ttl"
    if abs(values["tcprtt"] - values["synack"] - values["ackdat"]) > 0.000002:
        return "handshake_inconsistent"
    if not all(1 <= values[k] <= 100 for k in ("ct_srv_dst", "ct_dst_src_ltm")) or values["ct_state_ttl"] > 6:
        return "invalid_connection_statistic"
    return None


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEATURES + ["attack_cat", "label"])
        writer.writeheader()
        writer.writerows(records)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    heldout = {}
    for split in ("validation", "test"):
        heldout[split] = {fields_and_key(row)[1] for _, row in rows(ROOT / f"data/splits_v1/{split}.csv")}
    blocked = heldout["validation"] | heldout["test"]
    print("Loaded held-out feature signatures", flush=True)

    base_groups, base_labels = {}, {}
    base_count = 0
    for row_number, row in rows(BASE):
        base_count += 1
        fields, key = fields_and_key(row)
        base_labels.setdefault(key, set()).add((row["label"], row["attack_cat"]))
        base_groups.setdefault(key, (fields | {"attack_cat": row["attack_cat"], "label": row["label"]}, "UNSW", row_number, row["attack_cat"]))
    conflicts = {key for key, labels in base_labels.items() if len(labels) > 1}
    base_overlap = set(base_groups) & blocked
    base = [record for key, record in base_groups.items() if key not in conflicts and key not in blocked]
    # All original inputs are blocked, including the ambiguous groups removed above.
    blocked.update(base_groups)

    # First pass: identify identical 18-feature inputs with contradictory labels.
    masks = {}
    invalid_signatures = 0
    for _, row in rows(CIC):
        try:
            _, key = fields_and_key(row)
        except (ValueError, OverflowError):
            invalid_signatures += 1
            continue
        category = row["category"]
        mask = 1 if category == "BENIGN" else 2 if category.startswith("DoS ") else 4
        masks[key] = masks.get(key, 0) | mask
    print("Checked CIC feature/label conflicts", flush=True)

    reservoirs = {category: [] for category in CAPS}
    rngs = {category: random.Random(f"{SEED}:{category}") for category in CAPS}
    eligible, excluded = Counter(), Counter()
    seen = set()
    for row_number, row in rows(CIC):
        category = row["category"]
        if category not in CAPS:
            continue
        issue = quality_issue(row)
        if issue:
            excluded[issue] += 1
            continue
        fields, key = fields_and_key(row)
        expected_mask = 1 if category == "BENIGN" else 2
        if masks[key] != expected_mask:
            excluded["conflicting_cic_label"] += 1
            continue
        if key in blocked:
            excluded["overlap_with_unsw_or_heldout"] += 1
            continue
        if key in seen:
            excluded["duplicate_cic_input"] += 1
            continue
        seen.add(key)
        eligible[category] += 1
        label, attack_cat = ("0", "Normal") if category == "BENIGN" else ("1", "DoS")
        record = (fields | {"attack_cat": attack_cat, "label": label}, "CIC17", row_number, category)
        bucket = reservoirs[category]
        if len(bucket) < CAPS[category]:
            bucket.append(record)
        else:
            index = rngs[category].randrange(eligible[category])
            if index < CAPS[category]:
                bucket[index] = record
    assert all(len(reservoirs[k]) == cap for k, cap in CAPS.items())
    additions = [record for bucket in reservoirs.values() for record in bucket]
    records = base + additions
    random.Random(SEED).shuffle(records)
    keys = {fields_and_key(record[0])[1] for record in records}
    assert len(keys) == len(records)
    assert not any(keys & keyset for keyset in heldout.values())

    write_csv(OUT / "train_samples.csv", (record[0] for record in records))
    with (OUT / "sample_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["training_row", "source", "source_data_row", "original_category"])
        for i, (_, source, row_number, category) in enumerate(records, 1):
            writer.writerow([i, source, row_number, category])

    # Reuse the exact 795-row validation set from earlier model comparisons.
    validation_source = ROOT / "data/evaluation_local/validation_subset.csv"
    validation = []
    for _, row in rows(validation_source):
        fields, key = fields_and_key(row)
        assert key in heldout["validation"] and key not in keys
        validation.append(fields | {"attack_cat": row["attack_cat"], "label": row["label"]})
    assert len(validation) == 795
    write_csv(OUT / "validation_samples.csv", validation)
    shutil.copyfile(ROOT / "prompter.py", OUT / "prompter_snapshot.txt")

    report = {
        "seed": SEED, "features": FEATURES,
        "source_url": "https://zenodo.org/records/21879932",
        "unsw_original_rows": base_count, "unsw_unique_inputs": len(base_groups),
        "unsw_conflicting_input_groups_removed": len(conflicts),
        "unsw_heldout_input_groups_removed": len(base_overlap),
        "unsw_retained": len(base),
        "cic_sampling": "Uniform reservoir sampling of unique eligible inputs per subtype, without replacement; TCP only for both normal and DoS",
        "cic_invalid_signatures": invalid_signatures,
        "cic_eligible_counts": eligible, "cic_excluded_counts": excluded,
        "cic_selected_counts": {k: len(v) for k, v in reservoirs.items()},
        "train_total": len(records), "validation_total": len(validation),
        "class_counts": Counter(record[0]["attack_cat"] for record in records),
        "source_counts": Counter(record[1] for record in records),
        "unique_training_inputs": len(keys),
        "training_overlap_with_heldout": {k: len(keys & v) for k, v in heldout.items()},
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (BASE, CIC, validation_source, ROOT / "data/splits_v1/validation.csv", ROOT / "data/splits_v1/test.csv")},
        "prompter_sha256": sha256(ROOT / "prompter.py"),
        "notes": ["Labels are kept outside model input; no features imputed or synthesized.", "CIC ct_* values retained from the full extraction, not recalculated after sampling.", "Held-out UNSW labels were not used for training selection; feature signatures only used to exclude overlap.", "Validation CSV is the existing fixed 795-row UNSW subset. No new CIC holdout is evaluated by this preparation."]
    }
    (OUT / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("unsw_retained", "cic_selected_counts", "train_total", "class_counts", "training_overlap_with_heldout")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
