"""Build leakage-checked training and local benchmark datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


FP = Path(__file__).resolve().parents[1]
DATA = FP / "data"
SEED = 42
READ = {"dtype": str, "keep_default_na": False}
EXCLUDED = {
    "packet_id", "timestamp", "srcip", "dstip", "sport", "dsport", "Stime",
    "Ltime", "verdict", "source_file",
}
CATEGORIES = {
    "Normal", "Generic", "Exploits", "Fuzzers", "Reconnaissance",
    "Analysis", "Backdoor", "Shellcode", "Worms",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proportional_counts(counts, size, minimum=0):
    """Apportion exactly size rows, with class floors and largest remainders."""
    floor = counts.clip(upper=minimum)
    require(floor.sum() <= size <= counts.sum(), "Requested sample is infeasible.")
    quotas = floor.copy()
    eligible = counts
    remaining = size
    while not eligible.empty:
        ideal = eligible / eligible.sum() * remaining
        below_floor = ideal < floor.loc[eligible.index]
        if not below_floor.any():
            whole = ideal.astype(int)
            remainders = (ideal - whole).sort_values(ascending=False, kind="stable")
            whole.loc[remainders.index[:remaining - int(whole.sum())]] += 1
            quotas.loc[eligible.index] = whole
            break
        remaining -= int(floor.loc[eligible.index[below_floor]].sum())
        eligible = eligible.loc[~below_floor]
    require(quotas.sum() == size and quotas.le(counts).all(), "Invalid category quotas.")
    return quotas


def assign_test_groups(group_ids, categories):
    groups = categories.groupby(group_ids, sort=False).agg(["first", "size"])
    groups = groups.rename(columns={"first": "attack_cat"})
    target_rows = proportional_counts(categories.value_counts().sort_index(),
                                      (len(categories) + 4) // 5)
    _, initial_test = train_test_split(
        groups, test_size=0.2, stratify=groups["attack_cat"], random_state=SEED
    )
    in_test = pd.Series(groups.index.isin(initial_test.index), index=groups.index)
    actual_rows = initial_test.groupby("attack_cat")["size"].sum()
    # Move only singleton groups to hit row-level quotas without splitting any key.
    for category, difference in target_rows.sub(actual_rows, fill_value=0).items():
        if difference == 0:
            continue
        candidates = groups.loc[
            groups["attack_cat"].eq(category) & groups["size"].eq(1)
            & in_test.eq(difference < 0)
        ]
        count = int(abs(difference))
        require(len(candidates) >= count, f"Too few singleton groups for {category}.")
        selected = candidates.sample(n=count, random_state=SEED).index
        in_test.loc[selected] = difference > 0
    test_mask = group_ids.map(in_test)
    require(categories.loc[test_mask].value_counts().sort_index().equals(target_rows),
            "Test partition does not match the category quotas.")
    return test_mask


def sample_attacks(frame, size):
    quotas = proportional_counts(frame["attack_cat"].value_counts().sort_index(), size, 10)
    samples = []
    for category, rows in frame.groupby("attack_cat"):
        sample = rows.sample(n=int(quotas[category]), replace=False, random_state=SEED)
        require(len(sample) >= min(10, len(rows)), f"Missing attack coverage for {category}.")
        samples.append(sample)
    return pd.concat(samples).sample(frac=1, random_state=SEED)


def test_sets(test_pool, group_ids):
    normal_pool = test_pool.loc[test_pool["Label"].eq("0")]
    attack = test_pool.loc[test_pool["Label"].eq("1")]
    normal = normal_pool.sample(n=10_000, replace=False, random_state=SEED)
    normal_keys = group_ids.loc[normal.index]
    remaining_normal = normal_pool.loc[~group_ids.loc[normal_pool.index].isin(normal_keys)]
    realistic_normal = remaining_normal.sample(
        n=18_000, replace=False, random_state=SEED
    )
    realistic_attack = sample_attacks(attack, 2_000)
    realistic_small_attack = sample_attacks(realistic_attack, 400)
    realistic = pd.concat([realistic_normal, realistic_attack]).sample(frac=1, random_state=SEED)
    realistic_small = pd.concat([
        realistic_normal.sample(n=3_600, replace=False, random_state=SEED),
        realistic_small_attack,
    ]).sample(frac=1, random_state=SEED)
    require(not group_ids.loc[realistic_normal.index].isin(normal_keys).any(),
            "Normal and realistic sets reuse normal comparison keys.")
    print("Normal vs realistic normal key overlap: 0", flush=True)
    require(set(attack["attack_cat"]) == CATEGORIES - {"Normal"},
            "The test pool must include all eight attack categories.")
    return {
        "normal.csv": (normal, 10_000, 0),
        "attack.csv": (attack, 0, len(attack)),
        "realistic.csv": (realistic, 18_000, 2_000),
        "normal_small.csv": (normal.sample(n=2_000, random_state=SEED), 2_000, 0),
        "attack_small.csv": (sample_attacks(attack, 2_000), 0, 2_000),
        "realistic_small.csv": (realistic_small, 3_600, 400),
    }


def write_checked(frame, path, columns):
    require(list(frame.columns) == columns, f"Wrong columns for {path.name}.")
    require(frame["attack_cat"].isin(CATEGORIES).all(), f"Invalid category in {path.name}.")
    require(frame["verdict"].isin(("DENY", "PERMIT", "DROP")).all(),
            f"Invalid verdict in {path.name}.")
    frame.to_csv(path, index=False, encoding="utf-8")
    offset = 0
    with pd.read_csv(path, chunksize=50_000, **READ) as reader:
        for chunk in reader:
            end = offset + len(chunk)
            require(list(chunk.columns) == columns, f"Unexpected CSV header for {path.name}.")
            expected = frame.iloc[offset:end].reset_index(drop=True)
            require(expected.equals(chunk.reset_index(drop=True)),
                    f"Written values differ for {path.name}, rows {offset}:{end}.")
            offset = end
    require(offset == len(frame), f"Written row count differs for {path.name}.")
    print(f"Verified CSV round trip: {path.name} ({len(frame):,} rows)", flush=True)


def main():
    reference = pd.read_csv(FP / "UNSW_NB15_final_project_30k.csv", **READ)
    full = pd.read_csv(DATA / "processed" / "unsw_clean_full.csv", **READ)
    test_columns = reference.columns.tolist()
    full_columns = test_columns + ["source_file"]
    require(list(full.columns) == full_columns, "Unexpected full dataset schema.")
    keys = [column for column in full_columns if column not in EXCLUDED]
    comparison = pd.concat([full[keys], reference[keys]], ignore_index=True)
    all_groups = comparison.groupby(keys, sort=False).ngroup()
    del comparison
    full_groups = all_groups.iloc[:len(full)]
    external_groups = all_groups.iloc[len(full):]
    overlap = full_groups.isin(external_groups)
    reverse_overlap = external_groups.isin(full_groups)
    print(f"Comparison columns: {len(keys)}", flush=True)
    print(f"Full dataset rows matching 30k: {overlap.sum():,} / {len(full):,}", flush=True)
    print(f"30k rows matching full dataset: {reverse_overlap.sum():,} / {len(reference):,}",
          flush=True)
    print(f"30k label counts: {reference['Label'].value_counts().to_dict()}", flush=True)
    print(f"30k distinct keys shared: {full_groups.loc[overlap].nunique():,}", flush=True)
    eligible_groups = full_groups.loc[~overlap]
    eligible = full.loc[~overlap]
    del full
    require(eligible["Label"].isin(("0", "1")).all(), "Invalid binary label in input.")
    test_mask = assign_test_groups(eligible_groups, eligible["attack_cat"])
    train_pool = eligible.loc[~test_mask]
    test_pool = eligible.loc[test_mask]
    require(not eligible_groups.loc[test_mask].isin(eligible_groups.loc[~test_mask]).any(),
            "Training and test pool keys overlap.")
    require(not eligible_groups.isin(external_groups).any(), "External 30k keys leaked.")
    print(f"Eligible: {len(eligible):,}; train pool: {len(train_pool):,}; "
          f"test pool: {len(test_pool):,}", flush=True)
    print(f"Train pool categories: {train_pool['attack_cat'].value_counts().sort_index().to_dict()}",
          flush=True)
    print(f"Test pool categories: {test_pool['attack_cat'].value_counts().sort_index().to_dict()}",
          flush=True)
    print("Train vs test key overlap: 0; 30k vs eligible key overlap: 0", flush=True)

    attack = train_pool.loc[train_pool["Label"].eq("1")]
    normal = train_pool.loc[train_pool["Label"].eq("0")].sample(
        n=len(attack), replace=False, random_state=SEED
    )
    train = pd.concat([attack, normal]).sample(frac=1, random_state=SEED)
    require(train["Label"].value_counts().to_dict() == {"0": len(attack), "1": len(attack)},
            "Training dataset is not strictly balanced.")
    require(not eligible_groups.loc[train.index].isin(eligible_groups.loc[test_pool.index]).any(),
            "Training dataset and test pool keys overlap.")
    sets = test_sets(test_pool, eligible_groups)
    splits_dir, sets_dir = DATA / "splits", DATA / "testsets"
    for path in (splits_dir, sets_dir):
        path.mkdir(exist_ok=True)
    write_checked(train, splits_dir / "train_balanced_50_50.csv", full_columns)
    write_checked(test_pool, splits_dir / "test_pool.csv", full_columns)
    for name, (rows, normals, attacks) in sets.items():
        output = rows[test_columns].assign(packet_id=np.arange(len(rows)).astype(str))
        require(len(output) == normals + attacks and output["Label"].eq("0").sum() == normals
                and output["Label"].eq("1").sum() == attacks, f"Incorrect label counts for {name}.")
        require(np.array_equal(output["packet_id"].astype("int64"), np.arange(len(output))),
                f"Nonconsecutive packet_id in {name}.")
        require(output["verdict"].equals(test_pool.loc[rows.index, "verdict"]),
                f"Verdict changed for {name}.")
        write_checked(output, sets_dir / name, test_columns)
    print("All split, leakage, schema, label, verdict and packet_id checks passed.", flush=True)


if __name__ == "__main__":
    main()
