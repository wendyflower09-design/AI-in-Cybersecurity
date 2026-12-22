"""Fit and select packet classifiers using only fit and validation CSVs."""

import json
import sys
from pathlib import Path
from time import perf_counter, process_time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder


FP = Path(__file__).resolve().parents[1]
ST = FP / "StudentTemplates"
RUN = FP / "runs" / "step3"
DATA = FP / "data" / "step3"
sys.path.insert(0, str(ST))

import checkPolicy
import features


NETID = "xh3119"
SEED = 42
TRAIN_THREADS = 4
WEIGHTS = np.array([15, 15, 30])
THRESHOLDS = [.01, .025, .05, .075, .10, .15, .20, .25, .30, .35, .40, .45, .50,
              .55, .60, .65, .70, .75, .80, .85, .90, .925, .95, .975, .99]
OVERRIDES = [.50, .65, .75, .85, .90, .95, .98, .995]
RULES = ("binary", "multiclass", "confidence", "either_attack", "override")
SIMPLICITY = {"binary": 0, "multiclass": 1, "either_attack": 2, "override": 3, "confidence": 4}
TIE_POINTS = 0.01
LGB_PARAMS = {
    "compact": dict(n_estimators=140, num_leaves=31, max_depth=7,
                    learning_rate=.09, min_child_samples=30),
    "medium": dict(n_estimators=240, num_leaves=63, max_depth=10,
                   learning_rate=.065, min_child_samples=25),
    "regularized": dict(n_estimators=300, num_leaves=47, max_depth=9,
                        learning_rate=.055, min_child_samples=40, reg_lambda=2.0),
}
RF_PARAMS = dict(n_estimators=80, max_depth=14, min_samples_leaf=5, max_features="sqrt")
TRUTH_COLUMNS = ["Label", "attack_cat", "verdict"]


def pipeline(classifier):
    transformer = ColumnTransformer([
        ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         list(features.CATEGORICAL_COLUMNS)),
        ("numbers", "passthrough", list(features.NUMERIC_COLUMNS)),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([
        ("features", FunctionTransformer(features.build_features)),
        ("columns", transformer),
        ("classifier", classifier),
    ])


def fit_models(fit, validation):
    inputs = fit.drop(columns=TRUTH_COLUMNS)
    models = {}
    scores = []
    for task, target_column in (("binary", "Label"), ("multiclass", "attack_cat")):
        target = fit[target_column]
        sample_weight = None
        if task == "multiclass":
            counts = target.value_counts()
            factors = np.sqrt(len(target) / (len(counts) * counts)).clip(upper=8.0)
            sample_weight = target.map(factors).to_numpy()
            print(f"Multiclass class weight multipliers: {factors.sort_index().to_dict()}", flush=True)
        for name, parameters in [*LGB_PARAMS.items(), ("random_forest", RF_PARAMS)]:
            kwargs = dict(random_state=SEED, n_jobs=TRAIN_THREADS)
            if name == "random_forest":
                classifier = RandomForestClassifier(**parameters, **kwargs)
                fit_options = {}
            else:
                classifier = LGBMClassifier(
                    **parameters, **kwargs, verbosity=-1, deterministic=True, force_col_wise=True
                )
                fit_options = {"classifier__categorical_feature": list(features.CATEGORICAL_COLUMNS)}
            started = perf_counter()
            model = pipeline(classifier).fit(inputs, target,
                                             classifier__sample_weight=sample_weight, **fit_options)
            elapsed = perf_counter() - started
            probabilities = model.predict_proba(validation["features"])
            class_names = model.classes_
            predicted = class_names[probabilities.argmax(axis=1)]
            truth = validation[target_column]
            focus = [label for label in class_names if label != "Normal"] if task == "multiclass" else [1]
            macro = f1_score(truth, predicted, labels=focus, average="macro", zero_division=0)
            scores.append({"task": task, "candidate": name, **parameters, "fit_s": elapsed,
                           "val_accuracy": accuracy_score(truth, predicted), "focus_f1": macro})
            models[task, name] = {"model": model, "probabilities": probabilities,
                                  "focus_f1": macro}
            print(f"{task} {name}: fit {elapsed:.3f}s, val accuracy "
                  f"{scores[-1]['val_accuracy']:.6f}, focus F1 {macro:.6f}", flush=True)
    return models, scores


def evaluation_data():
    names = ("val_normal", "val_attack", "val_realistic")
    data = pd.concat([pd.read_csv(DATA / f"{name}.csv", low_memory=False).assign(validation_set=i)
                      for i, name in enumerate(names)], ignore_index=True)
    inputs = data.drop(columns=[*TRUTH_COLUMNS, "validation_set"])
    context = {"policies": checkPolicy.load_policies(FP / "policy.yaml")}
    denied = checkPolicy.check_policy(inputs, context)["policy_decision"].eq("DENY").to_numpy()
    # DENY has precedence. Where policy disagrees with the recorded verdict, a
    # classifier can only affect the non-denied rows and can never predict DENY.
    truth = data["verdict"].to_numpy()
    group = data["validation_set"].to_numpy()
    size = np.bincount(group, minlength=3)
    return {"features": inputs, "Label": data["Label"], "attack_cat": data["attack_cat"],
            "denied": denied, "truth": truth, "group": group, "size": size}


def model_search(models, val):
    results = []
    denied, truth = val["denied"], val["truth"]
    correctly_denied = denied & (truth == "DENY")
    can_drop = ~denied & (truth == "DROP")
    can_permit = ~denied & (truth == "PERMIT")
    group, size = val["group"], val["size"]
    per_row_weight = WEIGHTS[group] / size[group]

    def record(binary_name, multi_name, threshold, rule, override, drop):
        correct = correctly_denied | (drop & can_drop) | (~drop & can_permit)
        accuracy = np.bincount(group, weights=correct, minlength=3) / size
        results.append({
            "binary_model": binary_name, "multiclass_model": multi_name,
            "binary_threshold": threshold, "rule": rule, "override_threshold": override,
            "normal_accuracy": accuracy[0], "attack_accuracy": accuracy[1],
            "realistic_accuracy": accuracy[2], "weighted_score": float(np.sum(per_row_weight[correct])),
        })

    for (task, multi_name), multi in models.items():
        if task != "multiclass":
            continue
        p_multi = multi["probabilities"]
        classes = multi["model"].classes_
        overall_best = p_multi.argmax(axis=1)
        multi_attack = classes[overall_best] != "Normal"
        confidence = p_multi.max(axis=1)
        for (task, binary_name), binary in models.items():
            if task != "binary":
                continue
            attack_index = np.flatnonzero(binary["model"].classes_ == 1).item()
            p_attack = binary["probabilities"][:, attack_index]
            for threshold in THRESHOLDS:
                binary_attack = p_attack >= threshold
                # Forced attack categories agree with positive binary predictions.
                # Conflict comparisons therefore matter only for binary-normal rows.
                adjusted_attack = binary_attack | multi_attack
                by_rule = {
                    "binary": binary_attack,
                    "multiclass": adjusted_attack,
                    "confidence": binary_attack | (multi_attack & (confidence > 1 - p_attack)),
                    "either_attack": binary_attack | adjusted_attack,
                }
                for rule, drop in by_rule.items():
                    record(binary_name, multi_name, threshold, rule, None, drop)
                for override in OVERRIDES:
                    drop = binary_attack | (multi_attack & (confidence >= override))
                    record(binary_name, multi_name, threshold, "override", override, drop)
    return pd.DataFrame(results)


def best_selection(search, models):
    lgb = search.loc[search["binary_model"].isin(LGB_PARAMS)
                     & search["multiclass_model"].isin(LGB_PARAMS)]
    near = lgb.loc[lgb["weighted_score"].ge(lgb["weighted_score"].max() - TIE_POINTS)].copy()
    near["simplicity"] = near["rule"].map(SIMPLICITY)
    near["category_f1"] = near["multiclass_model"].map(
        {name: models["multiclass", name]["focus_f1"] for name in LGB_PARAMS}
    )
    near["threshold_distance"] = near["binary_threshold"].sub(.5).abs()
    return near.sort_values(["simplicity", "weighted_score", "category_f1", "threshold_distance"],
                            ascending=[True, False, False, True], kind="stable").iloc[0].to_dict()


def compare_threads(binary, multi, packets):
    rows = []
    for jobs in (1, None):
        for model in (binary, multi):
            model.set_params(classifier__n_jobs=jobs)
        def predict():
            return binary.predict_proba(packets), multi.predict_proba(packets)
        predict()
        details = []
        for _ in range(3):
            tick, cpu = perf_counter(), process_time()
            predict()
            details.append((perf_counter() - tick, process_time() - cpu))
        wall, cpu = np.median(details, axis=0)
        rows.append({"n_jobs": jobs, "packets": len(packets), "wall_s": wall, "cpu_s": cpu,
                     "cpu_pct_one_core": 100 * cpu / wall, "packets_per_s": len(packets) / wall,
                     "trials": details})
        print(f"Threads {jobs!r}: {wall:.6f}s wall, {cpu:.6f}s process CPU, "
              f"{len(packets) / wall:,.0f} packets/s", flush=True)
    # Prefer one worker if its wall time is within 10% and it consumes no more CPU.
    one, default = rows
    jobs = (1 if one["wall_s"] <= default["wall_s"] * 1.10 and one["cpu_s"] <= default["cpu_s"]
            else min(rows, key=lambda row: row["wall_s"])["n_jobs"])
    for model in (binary, multi):
        model.set_params(classifier__n_jobs=jobs)
    return rows, jobs


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    fit = pd.read_csv(DATA / "fit.csv", low_memory=False)
    val = evaluation_data()
    models, parameters = fit_models(fit, val)
    search = model_search(models, val)
    search.to_csv(RUN / "validation_search.csv", index=False)
    selection = best_selection(search, models)
    for key, value in list(selection.items()):
        if pd.isna(value):
            selection[key] = None
    binary = models["binary", selection["binary_model"]]["model"]
    multi = models["multiclass", selection["multiclass_model"]]["model"]
    realistic = (val["group"] == 2) & ~val["denied"]
    timings, jobs = compare_threads(binary, multi, val["features"].loc[realistic])
    filenames = {}
    for task, model, module in (
        ("binary", binary, "binaryClassification"), ("multiclass", multi, "multiClassClassification")
    ):
        filename = f"{NETID}_{module}_lgbm.joblib"
        stage = RUN / filename
        joblib.dump(model, stage, compress=3)
        size = stage.stat().st_size
        if size > 10_000_000:
            raise ValueError(f"{filename} is {size:,} bytes, beyond the 10 MB target.")
        stage.replace(ST / filename)
        filenames[task] = {"filename": filename, "bytes": size}
        print(f"Saved {filename}: {size:,} bytes", flush=True)
    result = {"selection": selection, "selection_tolerance": TIE_POINTS,
              "max_lgbm_score": float(search.loc[search["binary_model"].ne("random_forest")
                                                & search["multiclass_model"].ne("random_forest"),
                                                "weighted_score"].max()),
              "parameters": parameters, "threads": timings, "n_jobs": jobs, "models": filenames,
              "base_features": list(features.FEATURE_COLUMNS)}
    (RUN / "training_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Selection: {selection}", flush=True)
    print("Kept the original fit-only models; validation was used only for selection.", flush=True)


if __name__ == "__main__":
    main()
