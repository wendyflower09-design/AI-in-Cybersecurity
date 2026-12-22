"""Measure training-domain differences before selecting sampling strata."""

import json

import pandas as pd

from make_splits import READ
from split_30k import OUTPUT, PRIOR, RUN


DISCRETE = ("sttl", "dttl", "ct_state_ttl", "state", "proto", "service")
QUANTILES = (.10, .25, .50, .75, .90, .99)


def main():
    raw = pd.read_csv(PRIOR / "fit.csv", **READ)
    course = pd.read_csv(OUTPUT / "k30_fit.csv", **READ)
    populations = {"Normal": ("Label", "0"), "Attack (all)": ("Label", "1")}
    populations.update({c: ("attack_cat", c) for c in sorted(set(raw["attack_cat"]) - {"Normal"})})
    distribution = []
    summary = {}
    for name, (column, value) in populations.items():
        parts = [frame.loc[frame[column].eq(value)] for frame in (raw, course)]
        entry = {"rows": [len(part) for part in parts], "fields": {},
                 "sbytes": [pd.to_numeric(part["sbytes"], errors="coerce").quantile(QUANTILES)
                            .tolist() for part in parts]}
        for field in DISCRETE:
            counts = pd.concat([part[field].value_counts(normalize=True) for part in parts],
                               axis=1, keys=["raw", "k30"]).fillna(0)
            counts["difference"] = counts["k30"] - counts["raw"]
            ranking = counts["difference"].abs().sort_values(ascending=False, kind="stable")
            entry["fields"][field] = {"tv": float(ranking.sum() / 2),
                                      "largest_changes": counts.loc[ranking.head(3).index]
                                      .reset_index(names="value").to_dict("records")}
            for item, row in counts.iterrows():
                distribution.append({"population": name, "field": field, "value": item,
                                     **row.to_dict()})
        summary[name] = entry
    pd.DataFrame(distribution).to_csv(RUN / "shift_distributions.csv", index=False)
    payload = {"quantiles": QUANTILES, "populations": summary}
    (RUN / "shift_summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False),
                                          encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
