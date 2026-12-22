"""Rank feature associations among attack classes using training data only."""
import ast
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/attack_feature_analysis"
CATEGORIES = ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]
CATEGORICAL = {"proto", "service", "state"}


def feature_names(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "features" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise ValueError(f"No feature tuple in {path}")


def encode(values, categorical, bins):
    if categorical:
        _, encoded = np.unique(values, return_inverse=True)
        return encoded.astype(np.int64), {"method": "categorical", "distinct_values": int(encoded.max()) + 1}
    x = np.asarray([float(v) if v.strip() else np.nan for v in values], dtype=float)
    present = np.isfinite(x)
    unique = np.unique(x[present])
    if len(unique) <= 20:
        codes = np.searchsorted(unique, x)
        codes[~present] = len(unique)
        return codes, {"method": "discrete_numeric", "values": unique.tolist(), "missing_separate_bin": int((~present).sum())}
    edges = np.unique(np.quantile(x[present], np.linspace(0, 1, bins + 1)[1:-1]))
    codes = np.searchsorted(edges, x, side="right")
    codes[~present] = len(edges) + 1
    return codes, {"method": "quantile_bins", "edges": edges.tolist(), "missing_separate_bin": int((~present).sum())}


def balanced_information(x, labels, sizes):
    """JS divergence: class vs equal-weight mixture of the other attack classes.

    Equivalent to binary mutual information with equal target/rest priors.
    No ordinal codes for protocols and no arbitrary Pearson label encoding.
    """
    width = int(x.max()) + 1
    counts = np.bincount(labels * width + x, minlength=len(sizes) * width).reshape(len(sizes), width)
    p = counts / sizes[:, None]
    q = (p.sum(axis=0, keepdims=True) - p) / (len(sizes) - 1)
    middle = (p + q) / 2
    def kl(a):
        valid = a > 0
        terms = np.zeros_like(a)
        terms[valid] = a[valid] * np.log2(a[valid] / middle[valid])
        return terms.sum(axis=1)
    return (kl(p) + kl(q)) / 2


def main():
    current = feature_names(ROOT / "prompter.py")
    all_features = feature_names(ROOT / "data/training_41features/prompter_41features.py")
    data = {name: [] for name in all_features}
    labels = []
    with (ROOT / "data/splits_v1/train_pool.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["label"] != "1":
                continue
            labels.append(CATEGORIES.index(row["attack_cat"]))
            for name in all_features:
                data[name].append(row[name])
    labels = np.asarray(labels, dtype=np.int64)
    sizes = np.bincount(labels, minlength=len(CATEGORIES))
    print("Attack training counts:", dict(zip(CATEGORIES, sizes.tolist())), flush=True)
    matrices, schemes = {}, {}
    # Repeat with another bin count to expose sensitivity of numerical rankings.
    for bins in (10, 20):
        encoded = [encode(data[n], n in CATEGORICAL, bins) for n in all_features]
        observed = np.asarray([balanced_information(x, labels, sizes) for x, _ in encoded]).T
        null = np.zeros_like(observed)
        rng = np.random.default_rng(42)
        for _ in range(100):
            shuffled = rng.permutation(labels)
            null += np.asarray([balanced_information(x, shuffled, sizes) for x, _ in encoded]).T
        matrices[bins] = {"raw": observed, "null_mean": null / 100, "corrected": np.maximum(0, observed - null / 100)}
        schemes[bins] = dict(zip(all_features, [method for _, method in encoded]))
        print(f"Finished {bins}-bin analysis", flush=True)
    OUT.mkdir(exist_ok=True)
    report = {"source": "data/splits_v1/train_pool.csv", "attack_only_rows": len(labels), "class_counts": dict(zip(CATEGORIES, sizes.tolist())), "normal_excluded": True, "external_supplements_excluded": True, "heldout_data_used": False, "method": "One attack class versus equal-weight mixture of other eight attack classes; equal binary priors; JS divergence (bits), subtract mean of 100 shuffled-label scores, floor at zero", "seed": 42, "current_features": current, "feature_encoding": schemes, "rankings": {}}
    records = []
    for i, category in enumerate(CATEGORIES):
        rankings = {}
        for bins in (10, 20):
            ordered = sorted(range(len(all_features)), key=lambda j: matrices[bins]["corrected"][i, j], reverse=True)
            rankings[str(bins)] = {
                "current18": [{"feature": all_features[j], "score_bits": float(matrices[bins]["corrected"][i, j])} for j in ordered if all_features[j] in current],
                "all41": [{"feature": all_features[j], "score_bits": float(matrices[bins]["corrected"][i, j])} for j in ordered],
            }
            for rank, j in enumerate(ordered, 1):
                records.append({"attack_type": category, "quantile_bins": bins, "feature": all_features[j], "in_current18": all_features[j] in current, "rank_all41": rank, **{key + "_bits": float(matrix[i, j]) for key, matrix in matrices[bins].items()}})
        report["rankings"][category] = rankings
        print(category, "current18:", [(r["feature"], round(r["score_bits"], 3)) for r in rankings["10"]["current18"][:5]], "all41:", [r["feature"] for r in rankings["10"]["all41"][:5]], flush=True)
    with (OUT / "feature_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (OUT / "analysis_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
