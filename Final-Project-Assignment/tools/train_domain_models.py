"""Evaluate domain adaptations, lock thresholds, and stage the winning models."""

import json
import shutil
from time import perf_counter, process_time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

from build_domain_training import ORIGIN, WEIGHT
from split_30k import OUTPUT, PRIOR, RUN
from train_models import (FP, LGB_PARAMS, NETID, OVERRIDES, RULES, SEED, SIMPLICITY,
                          THRESHOLDS, TRAIN_THREADS, TRUTH_COLUMNS, checkPolicy, features)


COMBINED_TIE = .10
ACTION_WEIGHTS = np.array([15., 15., 30., 15., 15., 30.])
COMPACT = LGB_PARAMS["compact"]
SEARCH = {
    "compact": COMPACT,
    "deeper": dict(COMPACT, n_estimators=180, num_leaves=47, max_depth=8, learning_rate=.075),
    "smoother": dict(COMPACT, n_estimators=180, min_child_samples=45, reg_lambda=2.0),
}
FILES = {"binary": f"{NETID}_binaryClassification_lgbm.joblib",
         "multiclass": f"{NETID}_multiClassClassification_lgbm.joblib"}


def validation_data():
    names = ("normal", "attack", "realistic")
    parts = [pd.read_csv(root / f"{prefix}{name}.csv", low_memory=False).assign(group=i + offset)
             for root, prefix, offset in ((PRIOR, "val_", 0), (OUTPUT, "k30_val_", 3))
             for i, name in enumerate(names)]
    frame = pd.concat(parts, ignore_index=True)
    packets = frame.drop(columns=[*TRUTH_COLUMNS, "group"])
    policies = checkPolicy.load_policies(FP / "policy.yaml")
    denied = checkPolicy.check_policy(packets, {"policies": policies})["policy_decision"].eq("DENY")
    truth = frame["verdict"].to_numpy()
    group = frame["group"].to_numpy()
    return {"packets": packets, "group": group, "group_sizes": np.bincount(group),
            "deny_correct": denied & (truth == "DENY"), "deny": denied.to_numpy(),
            "can_drop": ~denied & (truth == "DROP"), "can_permit": ~denied & (truth == "PERMIT"),
            "category": frame["attack_cat"].to_numpy()}


def make_pipeline(parameters, include_ttl):
    numbers = [col for col in features.NUMERIC_COLUMNS
               if include_ttl or col not in features.TTL_COLUMNS]
    transformer = ColumnTransformer([
        ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         list(features.CATEGORICAL_COLUMNS)),
        ("numbers", "passthrough", numbers),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    classifier = LGBMClassifier(**parameters, random_state=SEED, n_jobs=TRAIN_THREADS,
                                verbosity=-1, deterministic=True, force_col_wise=True)
    return Pipeline([
        ("features", FunctionTransformer(features.build_features, kw_args={"include_ttl": include_ttl})),
        ("columns", transformer), ("classifier", classifier),
    ])


def train_pair(data_name, course_weight, params, include_ttl, val, candidate_name):
    training = pd.read_csv(OUTPUT / f"train_{data_name}.csv", low_memory=False)
    features_only = training.drop(columns=[*TRUTH_COLUMNS, ORIGIN, WEIGHT], errors="ignore")
    weights = training[WEIGHT].copy() if WEIGHT in training else pd.Series(1.0, index=training.index)
    if ORIGIN in training:
        weights.loc[training[ORIGIN].eq("k30")] *= course_weight
    if data_name in ("V2", "V2b", "V3"):
        totals = weights.groupby(training["Label"]).transform("sum")
        weights *= weights.sum() / (2 * totals)
    times = {}
    models = {}
    for task, target in (("binary", "Label"), ("multiclass", "attack_cat")):
        y = training[target]
        effective = weights
        if task == "multiclass":
            factors = np.sqrt(len(y) / (len(y.unique()) * y.value_counts())).clip(upper=8)
            effective = weights * y.map(factors)
        tick = perf_counter()
        model = make_pipeline(params, include_ttl).fit(
            features_only, y, classifier__sample_weight=effective.to_numpy(),
            classifier__categorical_feature=list(features.CATEGORICAL_COLUMNS)
        )
        times[task] = perf_counter() - tick
        models[task] = model

    binary = models["binary"]
    multi = models["multiclass"]
    attack_probability = binary.predict_proba(val["packets"])[:, np.flatnonzero(binary.classes_ == 1).item()]
    probs = multi.predict_proba(val["packets"])
    selected = probs.argmax(axis=1)
    predicted = multi.classes_[selected]
    attack_rows = val["group"] == 4
    categories = list(multi.classes_[multi.classes_ != "Normal"])
    metrics = {"course_attack_accuracy": accuracy_score(val["category"][attack_rows], predicted[attack_rows]),
               "course_attack_macro_f1": f1_score(val["category"][attack_rows], predicted[attack_rows],
                                                  labels=categories, average="macro", zero_division=0)}
    probabilities = (attack_probability, predicted != "Normal", probs.max(axis=1))
    result = {"candidate": candidate_name, "dataset": data_name, "course_weight": course_weight,
              "parameters": params, "include_ttl": include_ttl, "fit_seconds": times,
              "train_rows": len(training), "fit_label_counts": training["Label"].value_counts().to_dict(),
              **metrics, **score(val, attack_probability >= .60)}
    print(json.dumps(result), flush=True)
    return {"row": result, "models": models, "probabilities": probabilities}


def score(val, drop):
    correct = val["deny_correct"] | (drop & val["can_drop"]) | (~drop & val["can_permit"])
    counts = np.bincount(val["group"], weights=correct, minlength=6)
    acc = counts / val["group_sizes"]
    points = acc * ACTION_WEIGHTS
    raw, course = points[:3].sum(), points[3:].sum()
    return {"raw_accuracies": acc[:3].tolist(), "k30_accuracies": acc[3:].tolist(),
            "score_raw": float(raw), "score_k30": float(course),
            "combined": float(.7 * course + .3 * raw)}


def rank(candidates):
    """Within the prescribed 0.1-point band, prefer course attack macro-F1."""
    maximum = max(candidate["row"]["combined"] for candidate in candidates)
    near = [c for c in candidates if c["row"]["combined"] >= maximum - COMBINED_TIE]
    return max(near, key=lambda c: (c["row"]["course_attack_macro_f1"],
                                    c["row"]["course_attack_accuracy"], c["row"]["combined"]))


def tune(candidate, val):
    p_attack, multi_attack, multi_confidence = candidate["probabilities"]
    rows = []
    for threshold in THRESHOLDS:
        binary_attack = p_attack >= threshold
        cascade_attack = binary_attack | multi_attack
        candidates = [
            ("binary", None, binary_attack),
            ("multiclass", None, cascade_attack),
            ("confidence", None, binary_attack | (multi_attack & (multi_confidence > 1 - p_attack))),
            ("either_attack", None, binary_attack | cascade_attack),
            *[("override", override, binary_attack | (multi_attack & (multi_confidence >= override)))
              for override in OVERRIDES],
        ]
        for rule, override, drop in candidates:
            rows.append({"binary_threshold": threshold, "rule": rule,
                         "override_threshold": override, **score(val, drop)})
    search = pd.DataFrame(rows)
    search.to_csv(RUN / "threshold_search.csv", index=False)
    best = sorted(rows, key=lambda r: (-round(r["combined"], 10), SIMPLICITY[r["rule"]],
                                       abs(r["binary_threshold"] - .5)))[0]
    return best


def time_threads(models, sample):
    stats = []
    for width in (1, 2, 4, None):
        for model in models.values():
            model.set_params(classifier__n_jobs=width)

        def predict():
            for model in models.values():
                model.predict_proba(sample)

        predict()
        observations = []
        for _ in range(3):
            wall, cpu = perf_counter(), process_time()
            predict()
            observations.append((perf_counter() - wall, process_time() - cpu))
        elapsed, used = np.median(observations, axis=0)
        stats.append({"n_jobs": width, "rows": len(sample), "wall_s": elapsed, "cpu_s": used,
                      "cpu_pct_one_core": 100 * used / elapsed, "packets_per_s": len(sample) / elapsed,
                      "observations": observations})
        print(json.dumps(stats[-1]), flush=True)
    candidates = [row for row in stats if row["cpu_pct_one_core"] <= 400]
    winner = max(candidates or stats, key=lambda row: row["packets_per_s"])["n_jobs"]
    for model in models.values():
        model.set_params(classifier__n_jobs=winner)
    return winner, stats


def main():
    val = validation_data()
    options = []
    for dataset, weight in (("V0", 1), ("V1", 1), ("V1", 3), ("V1", 5)):
        name = dataset if dataset == "V0" else f"V1-w{weight}"
        options.append(train_pair(dataset, weight, COMPACT, True, val, name))
    course_weight = rank(options[1:4])["row"]["course_weight"]
    for dataset in ("V2", "V2b"):
        options.append(train_pair(dataset, course_weight, COMPACT, True, val, dataset))
    parent = rank(options[-2:])["row"]["dataset"]
    shutil.copyfile(OUTPUT / f"train_{parent}.csv", OUTPUT / "train_V3.csv")
    options.append(train_pair("V3", course_weight, COMPACT, False, val, "V3"))
    compact = options.copy()
    top = rank(compact)
    second = rank([candidate for candidate in compact if candidate is not top])
    for candidate in (top, second):
        row = candidate["row"]
        for variant, params in SEARCH.items():
            if variant != "compact":
                options.append(train_pair(row["dataset"], row["course_weight"], params,
                                          row["include_ttl"], val, f"{row['candidate']}-{variant}"))
    selected = rank(options)
    tuning = tune(selected, val)
    thread_rows = (val["group"] == 2) & ~val["deny"]
    jobs, timings = time_threads(selected["models"], val["packets"].loc[thread_rows])
    staged = RUN / "selected_models"
    staged.mkdir(exist_ok=True)
    sizes = {}
    for task, filename in FILES.items():
        path = staged / filename
        joblib.dump(selected["models"][task], path, compress=3)
        sizes[filename] = path.stat().st_size
        if sizes[filename] > 12_000_000:
            raise ValueError(f"{filename} exceeds the course's 12 MB limit.")
    payload = {"candidates": [entry["row"] for entry in options], "winner": selected["row"],
               "v2_course_weight": course_weight, "v3_parent": parent,
               "configuration": tuning, "threads": timings, "n_jobs": jobs, "model_sizes": sizes,
               "features": [column for column in features.FEATURE_COLUMNS if
                            selected["row"]["include_ttl"] or column not in features.TTL_COLUMNS]}
    (RUN / "selection.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("Locked", json.dumps({key: payload[key] for key in
                                ("winner", "configuration", "n_jobs", "model_sizes")}), flush=True)


if __name__ == "__main__":
    main()
