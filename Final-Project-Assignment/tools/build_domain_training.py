"""Build leakage-checked domain training candidates and their sample weights."""

import json
import math
import shutil

import pandas as pd

from make_splits import DATA, READ, SEED, proportional_counts, require
from split_30k import OUTPUT, PRIOR, PRIOR_VALIDATION, REFERENCE, RUN, comparison_keys, summarize


NORMAL_STRATA = ["sttl", "ct_state_ttl"]
ATTACK_STRATA = [*NORMAL_STRATA, "proto"]
WEIGHT = "_raw_weight"
ORIGIN = "_domain"


def strata(frame, columns, supported):
    key = frame[columns].agg("|".join, axis=1)
    return key.where(key.isin(supported), "other")


def support(course, columns, minimum):
    sizes = course[columns].value_counts()
    return {"|".join(pair) for pair, count in sizes.items() if count >= minimum}


def train_pool_exclusions(full, held_out, keys):
    comparisons = pd.concat([full[keys], *[frame[keys] for frame in held_out]], ignore_index=True)
    grouped = comparisons.groupby(keys, sort=False).ngroup()
    unique = grouped.iloc[len(full):].unique()
    return grouped.iloc[:len(full)].isin(unique)


def matched_normals(pool, course, size):
    common = support(course, NORMAL_STRATA, 15)
    course_strata = strata(course, NORMAL_STRATA, common)
    # Construct the raw key column without a Python callback on the full pool.
    raw_keys = pool[NORMAL_STRATA[0]].str.cat(pool[NORMAL_STRATA[1]], sep="|")
    raw_keys = raw_keys.where(raw_keys.isin(common), "other")
    counts = course_strata.value_counts().sort_index()
    desired = proportional_counts(counts * math.ceil(size / counts.sum()), size)
    capacity = raw_keys.value_counts().reindex(desired.index, fill_value=0)
    requested = desired.where(desired.le(capacity), capacity)
    remaining = size - int(requested.sum())
    if remaining:
        spare = raw_keys.value_counts().subtract(requested, fill_value=0).astype(int)
        spare = spare.loc[spare.gt(0)].sort_index()
        requested = requested.add(proportional_counts(spare, remaining), fill_value=0).astype(int)
    pieces = [pool.loc[raw_keys.eq(key)].sample(n=int(n), replace=False, random_state=SEED)
              for key, n in requested.items() if n]
    selected = pd.concat(pieces)
    require(len(selected) == size and selected.index.is_unique, "Normal resampling failed.")
    actual = raw_keys.loc[selected.index].value_counts()
    all_strata = sorted(set(desired.index) | set(actual.index))
    diagnostics = [{"stratum": key, "target": int(desired.get(key, 0)),
                    "available": int(raw_keys.eq(key).sum()), "sampled": int(actual.get(key, 0))}
                   for key in all_strata]
    return selected, diagnostics


def matched_attack_weights(raw, course):
    weights = pd.Series(1.0, index=raw.index)
    diagnostics = {}
    for category, rows in raw.groupby("attack_cat"):
        target = course.loc[course["attack_cat"].eq(category)]
        common = support(target, ATTACK_STRATA, 8)
        original = strata(rows, ATTACK_STRATA, common)
        shifted = strata(target, ATTACK_STRATA, common)
        observed = original.value_counts(normalize=True)
        desired = shifted.value_counts(normalize=True).reindex(observed.index, fill_value=0)
        # Shrink towards the raw distribution and cap ratios to limit variance.
        ratios = (.35 + .65 * desired / observed).clip(.35, 4.0)
        adjusted = original.map(ratios)
        weights.loc[rows.index] = adjusted / adjusted.mean()
        diagnostics[category] = {"strata": len(observed), "min_weight": float(weights.loc[rows.index].min()),
                                 "max_weight": float(weights.loc[rows.index].max()),
                                 "effective_count": float(weights.loc[rows.index].sum())}
    return weights, diagnostics


def main():
    fit = pd.read_csv(PRIOR / "fit.csv", **READ)
    full = pd.read_csv(DATA / "processed" / "unsw_clean_full.csv", **READ)
    course = pd.read_csv(REFERENCE, **READ)
    k30 = pd.read_csv(OUTPUT / "k30_fit.csv", **READ).reindex(columns=fit.columns, fill_value="")
    keys = comparison_keys(course.columns)
    validation = [pd.read_csv(PRIOR / f"{name}.csv", usecols=keys, **READ)
                  for name in PRIOR_VALIDATION]
    test = pd.read_csv(DATA / "splits" / "test_pool.csv", usecols=keys, **READ)
    exclusions = train_pool_exclusions(full, [course, fit, test, *validation], keys)
    unused_normal = full.loc[~exclusions & full["Label"].eq("0")]
    old_normal_count = fit["Label"].eq("0").sum()
    # Course fit has six more normal rows than attack rows; choose the raw normal
    # quota so the combined CSV has exactly as many normals as attacks.
    raw_attacks = fit.loc[fit["Label"].eq("1")].reset_index(drop=True)
    raw_normal_count = len(raw_attacks) + int(k30["Label"].eq("1").sum()) - int(k30["Label"].eq("0").sum())
    new_normal, strata_summary = matched_normals(
        unused_normal, k30.loc[k30["Label"].eq("0")], raw_normal_count
    )
    weighted_attacks, attack_summary = matched_attack_weights(
        raw_attacks, k30.loc[k30["Label"].eq("1")]
    )
    holdout = pd.concat([test, *validation, pd.read_csv(OUTPUT / "k30_val.csv", usecols=keys, **READ)],
                        ignore_index=True).drop_duplicates()
    shutil.copyfile(PRIOR / "fit.csv", OUTPUT / "train_V0.csv")
    v1 = pd.concat([fit.assign(**{ORIGIN: "raw", WEIGHT: 1.0}),
                    k30.assign(**{ORIGIN: "k30", WEIGHT: 1.0})], ignore_index=True)
    v2 = pd.concat([raw_attacks.assign(**{ORIGIN: "raw", WEIGHT: 1.0}),
                    new_normal.assign(**{ORIGIN: "raw", WEIGHT: 1.0}),
                    k30.assign(**{ORIGIN: "k30", WEIGHT: 1.0})], ignore_index=True)
    v2b = v2.copy()
    v2b.loc[:len(raw_attacks) - 1, WEIGHT] = weighted_attacks.to_numpy()
    assets = {"V0": fit, "V1": v1, "V2": v2, "V2b": v2b}
    overlap = {}
    for label, frame in assets.items():
        overlap[label] = len(frame[keys].merge(holdout[keys], on=keys, how="inner"))
        require(overlap[label] == 0, f"{label} overlaps a protected validation/test group.")
        if label != "V0":
            frame.to_csv(OUTPUT / f"train_{label}.csv", index=False, encoding="utf-8")
    require(v2["Label"].eq("0").sum() == v2["Label"].eq("1").sum(), "V2 is not 1:1.")
    result = {"unused_normal_rows": len(unused_normal),
              "available_sttl_254": int(unused_normal["sttl"].eq("254").sum()),
              "selected_sttl_254": int(new_normal["sttl"].eq("254").sum()),
              "v0_normal_count": int(old_normal_count), "v2_raw_normal_count": raw_normal_count,
              "normal_strata": strata_summary, "attack_weight_summary": attack_summary,
              "protected_overlap": overlap, "datasets": {
                  name: summarize(frame) for name, frame in assets.items()
              }}
    (RUN / "training_data.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
