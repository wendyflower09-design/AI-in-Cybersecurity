"""
checkPolicy.py - Task: policy checking

Decide, for every packet, whether it violates any of the given policies.
A violating packet is DENIED, and DENY overrides the classification results.
The policies are provided separately as a document.
Any approach is allowed.

Contract (checked by main.py):
  check_policy(packets, context) returns a DataFrame with exactly one row per
  input packet and these columns:
      packet_id        copied from the input
      policy_decision  "DENY" or "ALLOW"
      violated_policy  id(s) of the violated policies, ";"-separated, "" if none
      policy_reason    short human-readable reason, "" if none

`context` is shared by all modules (see warmUp.py). context["stage_results"] holds the validated outputs of the stages that already ran, keyed by "policy", "binary" and "multiclass".

Run this module on its own (checks the output against the contract above, and prints accuracy, precision, recall and F1 if the CSV has a `verdict` column):
    python checkPolicy.py --input labelled.csv --policies policy.yaml
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from helpers import parse_port, parse_ports

# Folder of your submission. Trained models are saved here, next to the template files.
# Load this task's model files by their uploaded names, e.g. MODELS_DIR / "abc123_checkPolicy_rf.onnx".
# If your approach uses trained models, see the rules in warmUp.py.
SUBMISSION_DIR = Path(__file__).parent
MODELS_DIR = SUBMISSION_DIR


def load_policies(policy_path: Path):
    """Load and validate policy YAML in file order."""
    document = yaml.safe_load(Path(policy_path).read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict) or not isinstance(document.get("policies"), list):
        raise ValueError("Policy YAML must contain a 'policies' list.")

    policies = []
    for number, entry in enumerate(document["policies"], start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Policy entry {number} must be a mapping.")
        fields = [entry.get(key) for key in ("policy_id", "policy", "transport")]
        if not all(isinstance(value, str) and value.strip() for value in fields):
            raise ValueError(f"Policy entry {number} needs a policy_id, policy and transport.")
        policy_id, description, transport = (value.strip() for value in fields)
        specs = entry.get("ports")
        if not isinstance(specs, list):
            raise ValueError(f"{policy_id}: ports must be a list.")
        ports = set()
        for spec in specs:
            if type(spec) is int:
                start = end = parse_port(spec)
            elif isinstance(spec, str):
                bounds = re.fullmatch(r"([0-9]+)(?:\s*-\s*([0-9]+))?", spec.strip())
                start = parse_port(bounds[1]) if bounds else None
                end = parse_port(bounds[2]) if bounds and bounds[2] is not None else start
            else:
                start = end = None
            if start is None or end is None or start > end:
                raise ValueError(f"{policy_id}: invalid port specification {spec!r}.")
            ports.update(range(start, end + 1))
        policies.append({
            "policy_id": policy_id,
            "policy": description,
            "transport": transport.casefold(),
            "ports": frozenset(ports),
        })
    return policies


def check_policy(packets: pd.DataFrame, context: dict) -> pd.DataFrame:
    """Return one row per packet saying whether it violates any policy."""
    packet_ids = (packets["packet_id"] if "packet_id" in packets or len(packets)
                  else pd.Series(dtype="int64"))
    result = pd.DataFrame({
        "packet_id": packet_ids.reset_index(drop=True),
        "policy_decision": "ALLOW",
        "violated_policy": "",
        "policy_reason": "",
    })
    if len(packets) == 0:
        return result

    protocols = packets["proto"].reset_index(drop=True).astype("string").str.strip().str.casefold()
    source_ports = parse_ports(packets["sport"].reset_index(drop=True))
    dest_ports = parse_ports(packets["dsport"].reset_index(drop=True))
    for policy in context["policies"]:
        transport = policy["transport"]
        matching_protocol = protocols.eq(transport).fillna(False)
        source_hit = matching_protocol & source_ports.isin(policy["ports"])
        dest_hit = matching_protocol & dest_ports.isin(policy["ports"])
        hit = source_hit | dest_hit
        if not hit.any():
            continue

        source_text = (" from source port " + source_ports.loc[hit].astype("string")).where(
            source_hit.loc[hit], ""
        )
        dest_text = (" to destination port " + dest_ports.loc[hit].astype("string")).where(
            dest_hit.loc[hit], ""
        )
        description = policy["policy"]
        if description[-1] not in ".!?":
            description += "."
        reason = (f"Denied by {policy['policy_id']}: {description} {transport.upper()} traffic"
                  + source_text + dest_text + ".")
        flag_violation(result, hit, policy["policy_id"], reason)

    return result


def flag_violation(result: pd.DataFrame, mask, policy_id: str, reason: str | pd.Series) -> None:
    """Optional helper: mark the packets selected by `mask` (True/False per row, in the same order as `packets`) as DENY under `policy_id`.

    A packet that violates several policies keeps every id and reason, ";"-separated.
    """
    mask = pd.Series(mask).fillna(False).to_numpy(dtype=bool)
    result.loc[mask, "policy_decision"] = "DENY"
    for col, value in (("violated_policy", policy_id), ("policy_reason", reason)):
        current = result.loc[mask, col]
        result.loc[mask, col] = current.where(current.eq(""), current + ";") + value


if __name__ == "__main__":
    import main
    import warmUp

    parser = argparse.ArgumentParser(description="Run policy checking on its own")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--policies", required=True, type=Path)
    args = parser.parse_args()

    def scores(truth, predicted, focus_classes):
        """Precision, recall and F1, averaged over focus_classes, computed as the grader does.

        A 0/0 ratio counts as 0, e.g. precision for a class that is never predicted.
        """
        precisions, recalls, f1s = [], [], []
        for focus in focus_classes:
            true_positives = sum(t == focus and p == focus for t, p in zip(truth, predicted))
            predicted_count = sum(p == focus for p in predicted)
            actual_count = sum(t == focus for t in truth)
            precision = true_positives / predicted_count if predicted_count else 0.0
            recall = true_positives / actual_count if actual_count else 0.0
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        count = len(focus_classes) or 1
        return sum(precisions) / count, sum(recalls) / count, sum(f1s) / count

    def print_scores(truth, predicted, rows):
        """Print accuracy, then precision, recall and F1 for each (name, focus classes) row."""
        accuracy = sum(t == p for t, p in zip(truth, predicted)) / len(truth) if truth else 0.0
        print(f"accuracy: {accuracy:.4f}")
        for name, focus_classes in rows:
            precision, recall, f1 = scores(truth, predicted, focus_classes)
            print(f"{name:<24} precision {precision:.4f}   recall {recall:.4f}   F1 {f1:.4f}")

    data = pd.read_csv(args.input, low_memory=False)
    data.columns = data.columns.str.strip()
    # A packet should be denied exactly when its verdict is Deny.
    truth = None
    if "verdict" in data.columns:
        truth = ["DENY" if str(value).strip().lower() == "deny" else "ALLOW" for value in data["verdict"]]
    data = data.drop(columns=["label", "Label", "attack_cat", "verdict", "packet_id"], errors="ignore")
    data.insert(0, "packet_id", np.arange(len(data)))
    context = warmUp.warm_up({"policies": load_policies(args.policies)})
    context.setdefault("stage_results", {})
    out = check_policy(data, context)
    # The same check main.py runs: stops with an error if the output breaks the contract.
    out = main.validate_stage_output("policy", out, data["packet_id"])
    print(out["policy_decision"].value_counts().to_string())
    print(out.loc[out["policy_decision"] == "DENY"].head(10).to_string(index=False))
    if truth is not None:
        out = out.sort_values("packet_id")
        print_scores(truth, out["policy_decision"].tolist(), [("ALLOW", ["ALLOW"]), ("DENY", ["DENY"])])
        print("These task scores are for your own diagnosis. Grading scores only each packet's final action.")
