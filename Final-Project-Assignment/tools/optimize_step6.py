"""Diagnose class overlap and search only on the two validation domains."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from eval_step6 import CASES, FP, POLICY, RUN, ST, VALIDATION, read, save

import binaryClassification as binary
import checkPolicy
import features
import generateIOCReport as ioc
import main
import multiClassClassification as multi


SEED = 42
CLASSES = np.array(multi.ATTACK_CATEGORIES)
N = len(CLASSES)
BASE_MULTICLASS = multi.MODELS_DIR / "xh3119_multiClassClassification_lgbm.joblib"


def inputs_and_predictions(model=None):
    bmodel = binary.load_model()
    mmodel = model or multi.load_model()
    policies = checkPolicy.load_policies(POLICY)
    columns = {str(c): i for i, c in enumerate(CLASSES)}
    category_map = {category: i for i, category in enumerate(mmodel.classes_)}
    parts = []
    for d, (domain, cases) in enumerate(VALIDATION.items()):
        for j, (case, source) in enumerate(cases.items()):
            inputs = main.load_packets(source)
            truth = pd.read_csv(source, usecols=["attack_cat", "verdict"])
            denied = checkPolicy.check_policy(inputs, {"policies": policies})["policy_decision"].eq("DENY")
            assert np.array_equal(denied, truth["verdict"].eq("DENY"))
            probabilities = mmodel.predict_proba(inputs)[:, [category_map[c] for c in CLASSES]]
            fingerprints = pd.util.hash_pandas_object(features.build_features(inputs), index=False)
            parts.append(pd.DataFrame(probabilities).assign(
                binary=bmodel.predict_proba(inputs)[:, 1], group=3*d+j,
                category=truth["attack_cat"].replace({"Backdoors": "Backdoor"}).map(columns),
                drop=truth["verdict"].eq("DROP"), deny=denied, fingerprint=fingerprints,
                domain=domain, case=case,
            ))
    return pd.concat(parts, ignore_index=True)


def diagnosis(data):
    train = pd.read_csv(FP / "data/step3_5/train_V2b.csv", low_memory=False)
    attacks = data.loc[data["case"].eq("attack")]
    validation_features = []
    for sets in VALIDATION.values():
        validation_features.append(features.build_features(pd.read_csv(sets["attack"], low_memory=False)))
    fit = features.build_features(train)
    all_keys = pd.concat([fit, *validation_features], ignore_index=True)
    keys = all_keys.groupby(list(fit.columns), sort=False, dropna=False).ngroup()
    fit_keys, attack_keys = keys.iloc[:len(fit)], keys.iloc[len(fit):]
    fit_labels = pd.DataFrame({"key": fit_keys, "category": train["attack_cat"]})
    fit_distribution = fit_labels.groupby(["key", "category"]).size()
    ambiguous_keys = fit_distribution.reset_index().groupby("key").size().loc[lambda s: s.gt(1)].index
    offset = 0
    result = {}
    for domain, subset in attacks.groupby("domain", sort=False):
        n = len(subset)
        vkeys = attack_keys.iloc[offset:offset+n].to_numpy()
        offset += n
        votes = pd.DataFrame({"key": vkeys, "truth": CLASSES[subset["category"]]})
        probs = subset[list(range(N))].to_numpy()
        full = probs.argmax(axis=1)
        full[subset["binary"].ge(.75)] = probs[subset["binary"].ge(.75), 1:].argmax(axis=1) + 1
        votes["prediction"] = CLASSES[full]
        votes["ambiguous"] = votes["key"].isin(ambiguous_keys)
        votes["seen_in_train"] = votes["key"].isin(fit_keys)
        same = votes.groupby(["key", "truth"]).size()
        range_upper = int(same.groupby(level=0).max().sum())
        drop = ~subset["deny"].to_numpy() & (
            subset["binary"].ge(.75).to_numpy() | ((full != 0) & (probs.max(axis=1) >= .65))
        )
        result[domain] = {"count": n, "ambiguous": int(votes["ambiguous"].sum()),
                          "seen_in_train": int(votes["seen_in_train"].sum()),
                          "fit_ambiguous_keys": len(ambiguous_keys),
                          "validation_exact_key_oracle_correct": range_upper,
                          "ambiguous_truth": votes.loc[votes["ambiguous"], "truth"].value_counts().to_dict(),
                          "ambiguous_prediction": votes.loc[votes["ambiguous"], "prediction"].value_counts().to_dict(),
                          "confusion_all": pd.crosstab(votes["prediction"], votes["truth"]).to_dict(orient="index"),
                          "confusion_drop": pd.crosstab(votes.loc[drop, "prediction"],
                                                         votes.loc[drop, "truth"]).to_dict(orient="index")}
    save(RUN / "class_overlap.json", result)
    return result


class Simulator:
    def __init__(self, data):
        self.probs = data[list(range(N))].to_numpy()
        self.binary = data["binary"].to_numpy()
        self.group = data["group"].to_numpy()
        self.category = data["category"].to_numpy()
        self.deny = data["deny"].to_numpy()
        self.drop = data["drop"].to_numpy()
        self.size = np.bincount(self.group, minlength=6)

    def labels(self, weights, binary_threshold, override):
        adjusted = self.probs * weights
        binary_attack = self.binary >= binary_threshold
        pred = adjusted.argmax(axis=1)
        pred[binary_attack] = adjusted[binary_attack, 1:].argmax(axis=1) + 1
        conf = adjusted[np.arange(len(adjusted)), pred] / adjusted.sum(axis=1)
        dropped = binary_attack.copy()
        if override is not None:
            dropped |= (pred != 0) & (conf >= override)
        return pred, dropped & ~self.deny

    def score(self, weights, threshold=.75, override=.65, mask=None, coverage=None):
        pred, drop_pred = self.labels(weights, threshold, override)
        exact = pred == self.category
        relevant = self.drop & drop_pred
        table = coverage if coverage is not None else coverage_table(ioc._IMPACT_COVERAGE)
        credit = self.deny + .5 * relevant * (exact.astype(float) + table[pred, self.category])
        union = self.deny | self.drop | drop_pred
        correct = drop_pred == self.drop
        if mask is None:
            mask = slice(None)
        groups = self.group[mask]
        det = np.bincount(groups, weights=correct[mask], minlength=6) / np.bincount(groups, minlength=6)
        ioc_score = np.bincount(groups, weights=credit[mask], minlength=6) / np.bincount(
            groups, weights=union[mask], minlength=6
        )
        raw_det, course_det = det.reshape(2, 3) @ [15, 15, 30]
        raw_ioc, course_ioc = ioc_score.reshape(2, 3) @ [5, 10, 15]
        detection = .3 * raw_det + .7 * course_det
        ioc_value = .3 * raw_ioc + .7 * course_ioc
        return {"detection": float(detection), "ioc": float(ioc_value),
                "objective": float(detection+ioc_value), "raw_detection": float(raw_det),
                "course_detection": float(course_det), "raw_ioc": float(raw_ioc),
                "course_ioc": float(course_ioc)}


def coverage_table(mapping):
    return np.array([[actual in mapping.get(pred, (pred,)) for actual in CLASSES] for pred in CLASSES])


def coordinates(sim, mask):
    weights = np.ones(N)
    for i in range(1, N):
        options = [weights.copy() for _ in range(5)]
        for point, value in zip(options, (1., .60, .80, 1.25, 1.55)):
            point[i] = value
        weights = max(options, key=lambda p: sim.score(p, mask=mask)["objective"])
    return weights


def analyze_coverage(sim, weights, binary=.75, override=.65):
    pred, drop = sim.labels(weights, binary, override)
    results = {}
    chosen = {c: [c] for c in CLASSES}
    for domain, group in (("raw", 1), ("course", 4)):
        selection = (sim.group == group) & drop
        pred_classes = CLASSES[pred[selection]]
        truth = CLASSES[sim.category[selection]]
        table = pd.crosstab(pred_classes, truth)
        for cat, row in table.iterrows():
            for actual, count in row.items():
                if actual != cat and count / row.sum() >= .2 and actual not in chosen[cat]:
                    chosen[cat].append(actual)
        results[domain] = table.to_dict(orient="index")
    return chosen, results


def search(data, diagnose=True):
    if diagnose:
        diagnosis(data)
    sim = Simulator(data)
    baseline = sim.score(np.ones(N))
    actual = read(RUN / "baseline/evaluation.json")["combined"]
    assert np.isclose(actual["ioc"], baseline["ioc"]) and np.isclose(actual["detection"], baseline["detection"])
    keys = pd.Series(np.sort(data["fingerprint"].unique()))
    side = data["fingerprint"].isin(keys.sample(frac=.5, random_state=SEED)).to_numpy()
    proposals = [coordinates(sim, mask) for mask in (side, ~side)]
    both = np.sqrt(proposals[0] * proposals[1])
    cross = []
    for mask, train in zip((side, ~side), proposals, strict=True):
        cross.append({"base": sim.score(np.ones(N), mask=~mask),
                      "held_out": sim.score(train, mask=~mask),
                      "merged": sim.score(both, mask=~mask),
                      "weights": train.tolist(), "held_out_rows": int((~mask).sum())})
    accept_bias = all(min(x["held_out"]["objective"], x["merged"]["objective"]) > x["base"]["objective"]
                      for x in cross)
    weights = both if accept_bias else np.ones(N)
    coverage, matrices = analyze_coverage(sim, weights)
    changed_coverage = coverage_table(coverage)
    bias = sim.score(weights)
    impact = sim.score(weights, coverage=changed_coverage)
    def threshold_grid(table):
        return [{"binary": b, "override": o, **sim.score(weights, b, o, coverage=table)}
                for b in (.50, .60, .70, .75, .80, .90)
                for o in (None, .50, .60, .65, .75, .85, .95)]

    grid = threshold_grid(coverage_table(ioc._IMPACT_COVERAGE))
    strict_grid = threshold_grid(changed_coverage)
    best = max(grid, key=lambda r: r["objective"])
    strict_best = max(strict_grid, key=lambda r: r["objective"])
    final_coverage, final_confusion = analyze_coverage(sim, weights, best["binary"], best["override"])
    result = {"baseline": baseline, "bias": bias, "classes": CLASSES.tolist(),
              "bias_accepted": accept_bias, "weights": weights.tolist(), "cross": cross,
              "candidate_bias": sim.score(both), "coverage": coverage, "confusion": matrices,
              "impact": impact, "grid": grid, "best": best,
              "strict_grid": strict_grid, "strict_best": strict_best,
              "final_confusion": final_confusion, "final_candidates_at_twenty_pct": final_coverage,
              "final_strict_rescan": sim.score(weights, best["binary"], best["override"],
                                              coverage=coverage_table(final_coverage))}
    save(RUN / "search.json", result)
    print({k: result[k] for k in ("baseline", "bias_accepted", "weights", "candidate_bias", "impact", "best")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    search(inputs_and_predictions())
