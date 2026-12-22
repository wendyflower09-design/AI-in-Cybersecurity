"""Split the provided course data and build the course-distribution validation sets."""

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from make_splits import DATA, EXCLUDED, FP, READ, SEED, proportional_counts, require


OUTPUT = DATA / "step3_5"
RUN = FP / "runs" / "step3_5"
REFERENCE = FP / "UNSW_NB15_final_project_30k.csv"
PRIOR = DATA / "step3"
PRIOR_VALIDATION = ("val", "val_normal", "val_attack", "val_realistic")


def comparison_keys(columns):
    keys = [column for column in columns if column not in EXCLUDED]
    require(len(keys) == 43 and {"Label", "attack_cat"} <= set(keys),
            "Expected Step 3's 43 comparison columns, including the two labels.")
    return keys


def overlap_rows(left, right, keys):
    return len(left[keys].merge(right[keys].drop_duplicates(), on=keys, how="inner"))


def course_split(course, keys):
    gids = course.groupby(keys, sort=False).ngroup()
    groups = course["attack_cat"].groupby(gids, sort=False).agg(["first", "size"])
    _, start = train_test_split(groups, test_size=.5, stratify=groups["first"], random_state=SEED)
    picked = pd.Series(groups.index.isin(start.index), index=groups.index)
    normal = (course["Label"].eq("0").sum() // 2) // 9 * 9
    attack_counts = course.loc[course["Label"].eq("1"), "attack_cat"].value_counts().sort_index()
    targets = proportional_counts(attack_counts, len(course) // 2 - normal)
    targets.loc["Normal"] = normal
    for category, delta in targets.sub(start.groupby("first")["size"].sum(), fill_value=0).items():
        if delta:
            pool = groups.loc[groups["first"].eq(category) & groups["size"].eq(1)
                              & picked.eq(delta < 0)]
            selected = pool.sample(n=int(abs(delta)), random_state=SEED).index
            picked.loc[selected] = delta > 0
    mask = gids.map(picked)
    require(not gids.loc[mask].isin(gids.loc[~mask]).any(), "Course keys split across datasets.")
    require(course.loc[mask, "attack_cat"].value_counts().sort_index().equals(targets.sort_index()),
            "Course validation category quotas were not met.")
    return course.loc[~mask], course.loc[mask]


def summarize(frame):
    return {"rows": len(frame), **{
        col: {value: int(count) for value, count in frame[col].value_counts().sort_index().items()}
        for col in ("attack_cat", "Label", "verdict")
    }}


def main():
    OUTPUT.mkdir(exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    course = pd.read_csv(REFERENCE, **READ)
    keys = comparison_keys(course.columns)
    fit, val = course_split(course, keys)
    normal = val.loc[val["Label"].eq("0")]
    attack = val.loc[val["Label"].eq("1")]
    quota = proportional_counts(attack["attack_cat"].value_counts().sort_index(), len(normal) // 9, 5)
    chosen = [rows.sample(n=int(quota[category]), replace=False, random_state=SEED)
              for category, rows in attack.groupby("attack_cat")]
    realistic = pd.concat([normal, *chosen]).sample(frac=1, random_state=SEED)
    require(len(realistic) == len(normal) * 10 // 9 and len(normal) % 9 == 0,
            "Course realistic validation must contain all normals at exactly 90/10.")
    overlaps = {"k30_fit": overlap_rows(val, fit, keys)}
    for name in ("fit", *PRIOR_VALIDATION):
        old = pd.read_csv(PRIOR / f"{name}.csv", usecols=keys, **READ)
        overlaps[f"step3/{name}"] = overlap_rows(val, old, keys)
    require(not any(overlaps.values()), f"Course validation overlaps: {overlaps}")
    results = {}
    for name, frame in {"k30_fit": fit, "k30_val": val, "k30_val_normal": normal,
                        "k30_val_attack": attack, "k30_val_realistic": realistic}.items():
        path = OUTPUT / f"{name}.csv"
        require(frame.columns.equals(course.columns) and frame["packet_id"].is_unique,
                f"Unexpected schema or duplicate IDs in {name}")
        frame.to_csv(path, index=False, encoding="utf-8")
        require(pd.read_csv(path, **READ).equals(frame.reset_index(drop=True)), f"Round trip: {name}")
        results[name] = summarize(frame)
    summary = {"comparison_keys": keys, "overlap_rows": overlaps, "datasets": results}
    print(json.dumps(summary, indent=2), flush=True)
    (RUN / "course_split.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
