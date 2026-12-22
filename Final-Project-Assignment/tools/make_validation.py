"""Create the held-out validation data used for model and threshold selection."""

import pandas as pd
from sklearn.model_selection import train_test_split

from make_splits import DATA, EXCLUDED, FP, READ, SEED, proportional_counts, require


def validation_mask(balanced, group_ids):
    groups = balanced["attack_cat"].groupby(group_ids, sort=False).agg(["first", "size"])
    target = proportional_counts(balanced["attack_cat"].value_counts().sort_index(),
                                 (15 * len(balanced) + 99) // 100)
    _, initial = train_test_split(groups, test_size=0.15, stratify=groups["first"],
                                  random_state=SEED)
    selected = pd.Series(groups.index.isin(initial.index), index=groups.index)
    differences = target.sub(initial.groupby("first")["size"].sum(), fill_value=0)
    for category, difference in differences.items():
        if difference:
            candidates = groups.loc[groups["first"].eq(category) & groups["size"].eq(1)
                                    & selected.eq(difference < 0)]
            moved = candidates.sample(n=int(abs(difference)), random_state=SEED).index
            selected.loc[moved] = difference > 0
    mask = group_ids.map(selected)
    require(balanced.loc[mask, "attack_cat"].value_counts().sort_index().equals(target),
            "Validation category sizes differ from apportioned targets.")
    return mask


def summarize(name, frame):
    print(f"{name}: {len(frame):,} rows", flush=True)
    for column in ("attack_cat", "Label", "verdict"):
        print(f"  {column}: {frame[column].value_counts().sort_index().to_dict()}", flush=True)


def main():
    balanced = pd.read_csv(DATA / "splits" / "train_balanced_50_50.csv", **READ)
    pool_ids = pd.read_csv(DATA / "splits" / "test_pool.csv", usecols=["packet_id"], **READ)
    full = pd.read_csv(DATA / "processed" / "unsw_clean_full.csv", **READ)
    reference = pd.read_csv(FP / "UNSW_NB15_final_project_30k.csv", **READ)
    keys = [column for column in full if column not in EXCLUDED]
    require(len(keys) == 43, "Expected exactly the 43 comparison columns from Step 2.")
    require(full["packet_id"].astype("int64").eq(full.index.to_numpy()).all(),
            "Full dataset packet IDs must correspond to its row numbers.")

    comparison = pd.concat([full[keys], reference[keys]], ignore_index=True)
    all_groups = comparison.groupby(keys, sort=False).ngroup()
    del comparison
    full_groups = all_groups.iloc[:len(full)]
    reference_groups = all_groups.iloc[len(full):]
    held_out_groups = full_groups.iloc[pool_ids["packet_id"].astype(int)]
    covered = pd.concat([reference_groups, held_out_groups]).unique()
    balanced_groups = full_groups.iloc[balanced["packet_id"].astype(int)].reset_index(drop=True)
    require(not balanced_groups.isin(covered).any(), "Balanced training uses held-out keys.")
    is_val = validation_mask(balanced, balanced_groups)
    fit = balanced.loc[~is_val]
    val = balanced.loc[is_val]
    require(not balanced_groups.loc[is_val].isin(balanced_groups.loc[~is_val]).any(),
            "Fit and val keys overlap.")

    # Excluding every balanced key also prevents recycling normals equivalent to val rows.
    already_used = pd.concat([reference_groups, held_out_groups, balanced_groups]).unique()
    extra = full.loc[full["Label"].eq("0") & ~full_groups.isin(already_used)].sample(
        n=50_000, replace=False, random_state=SEED
    )
    require(not full_groups.loc[extra.index].isin(already_used).any(),
            "Extra normal keys overlap with balanced, test or 30k data.")
    normal = pd.concat([val.loc[val["Label"].eq("0")], extra], ignore_index=True)
    attack = val.loc[val["Label"].eq("1")]
    realistic_attack_count = min(len(attack), len(normal) // 9)
    quotas = proportional_counts(attack["attack_cat"].value_counts().sort_index(),
                                 realistic_attack_count)
    realistic_attacks = [
        group.sample(n=int(quotas[category]), replace=False, random_state=SEED)
        for category, group in attack.groupby("attack_cat")
    ]
    realistic = pd.concat([
        normal.sample(n=9 * realistic_attack_count, replace=False, random_state=SEED),
        *realistic_attacks,
    ]).sample(frac=1, random_state=SEED)
    require(normal["Label"].eq("0").all() and attack["Label"].eq("1").all()
            and realistic["Label"].eq("0").sum() == 9 * realistic["Label"].eq("1").sum(),
            "Unexpected validation composition.")
    print("Exact key overlap fit/val=0; balanced/test_pool or 30k=0; "
          "extra/balanced, test_pool, or 30k=0.", flush=True)
    summarize("extra_normal", extra)
    output = DATA / "step3"
    output.mkdir(exist_ok=True)
    for name, frame in {"fit": fit, "val": val, "val_normal": normal,
                        "val_attack": attack, "val_realistic": realistic}.items():
        require(not frame["packet_id"].duplicated().any(), f"Duplicate packet_id in {name}.")
        path = output / f"{name}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        require(pd.read_csv(path, **READ).equals(frame.reset_index(drop=True)),
                f"CSV round trip failed for {name}.")
        summarize(name, frame)


if __name__ == "__main__":
    main()
