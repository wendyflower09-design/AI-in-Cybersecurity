"""Run assert-based policy tests or time the policy stage on the full dataset."""

import argparse
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd


FP = Path(__file__).resolve().parents[1]
RUNS = FP / "runs"
sys.path.insert(0, str(FP / "StudentTemplates"))

import main
from checkPolicy import check_policy, load_policies
from helpers import parse_port, parse_ports


def test_ports():
    cases = [
        ("0x000b", 11), ("0X15", 21), ("0x20205321", None), ("-", None),
        ("", None), ("abc", None), ("-1", None), ("65536", None), ("65535", 65535),
        ("70000", None), (" 21 ", 21), (21, 21), (np.int64(21), 21), (21.0, 21),
        (np.float32(21), 21), (21.5, None), (float("nan"), None), (float("inf"), None),
        (True, None), (np.bool_(True), None), (None, None), (pd.NA, None), (0, 0),
        ("21.00", 21), ("21.01", None),
    ]
    for value, expected in cases:
        assert parse_port(value) == expected, (value, expected)

    inputs = [
        (pd.Series([1, 21, -1, 65535, 65536]), [1, 21, None, 65535, None]),
        (pd.Series([21.0, np.nan, 21.5, 0.0]), [21, None, None, 0]),
        (pd.Series([True, 1, "0X15", 21.0, None, "-", np.bool_(False), 0], dtype=object),
         [None, 1, 21, 21, None, None, None, 0]),
        (pd.Series([pd.NA, True, False], dtype="boolean"), [None, None, None]),
        (pd.Series([pd.NA, np.nan], dtype=object), [None, None]),
        (pd.Series([], dtype=object), []),
    ]
    for series, expected in inputs:
        series.index = pd.RangeIndex(5, 5 + len(series))
        pd.testing.assert_series_equal(
            parse_ports(series), pd.Series(expected, index=series.index, dtype="Int64")
        )
    print("PASS: scalar ports and nullable vectorized ports across integer, float and mixed dtypes")


def check_cases(policies, rows, expected):
    count = len(rows)
    frame = pd.DataFrame(rows, columns=["proto", "sport", "dsport"], index=[7] * count)
    frame.insert(0, "packet_id", np.arange(count, 0, -1))
    result = check_policy(frame, {"policies": policies})
    assert list(result["packet_id"]) == list(frame["packet_id"])
    assert list(result["violated_policy"]) == expected
    assert list(result["policy_decision"]) == ["DENY" if policy else "ALLOW" for policy in expected]
    assert result.loc[result["policy_decision"].eq("ALLOW"), "policy_reason"].eq("").all()
    main.validate_stage_output("policy", result, frame["packet_id"])
    return result


def test_policy():
    policies = load_policies(FP / "policy.yaml")
    mixed = check_cases(policies, [
        ("tcp", 0, 21), ("tcp", 21, 0), (" TCP ", 0, 21), ("udp", 0, 21),
        ("udp", 0, 161), ("tcp", 0, 161), ("tcp", 0, 6660), ("tcp", 0, 6669),
        ("tcp", 0, 6697), ("tcp", 0, 6659), ("tcp", 0, 6670), ("tcp", 0, "0x0015"),
        ("arp", "-", "-"), ("tcp", 110, 21), ("tcp", 21, 20), (None, 21, 21),
        (" ", 21, 21), ("tcp", True, "0x20205321"),
    ], [
        "POL-1", "POL-1", "POL-1", "", "POL-3", "", "POL-2", "POL-2", "POL-2",
        "", "", "POL-1", "", "POL-1;POL-4", "POL-1", "", "", "",
    ])
    reasons = mixed["policy_reason"]
    assert reasons[0].endswith("TCP traffic to destination port 21.")
    assert reasons[1].endswith("TCP traffic from source port 21.")
    first, second = reasons[13].split(";")
    assert first.startswith("Denied by POL-1:") and first.endswith("destination port 21.")
    assert second.startswith("Denied by POL-4:") and second.endswith("source port 110.")
    assert reasons[14].endswith("TCP traffic from source port 21 to destination port 20.")
    check_cases(policies, [("tcp", 0, 21), ("udp", 0, 161)], ["POL-1", "POL-3"])
    check_cases(policies, [
        ("tcp", np.nan, 21.0), ("tcp", 21.0, np.nan),
        ("tcp", 21.5, 65536.0), ("tcp", np.nan, np.nan),
    ], ["POL-1", "POL-1", "", ""])
    empty = check_policy(pd.DataFrame(), {})
    assert empty.empty and list(empty.columns) == list(mixed.columns)
    empty_id = pd.DataFrame({"packet_id": pd.Series([], dtype="int32")})
    assert check_policy(empty_id, {})["packet_id"].dtype == empty_id["packet_id"].dtype
    main.validate_stage_output("policy", empty, empty["packet_id"])
    print("PASS: course rules, range boundaries, empty inputs, multiple hits and endpoint reasons")


def test_dynamic_yaml():
    RUNS.mkdir(exist_ok=True)
    policy_yaml = (
        "policies:\n"
        "  - policy_id: POL-9\n    policy: Custom range\n    transport: ' UDP '\n"
        "    ports: [' 5000 - 5002 ', ' 21 ']\n"
        "  - policy_id: POL-8\n    policy: Custom single port\n    transport: udp\n"
        "    ports: [5002]\n"
    )
    with NamedTemporaryFile(dir=RUNS, suffix=".yaml", mode="w+", encoding="utf-8",
                            delete_on_close=False) as handle:
        handle.write(policy_yaml)
        handle.flush()
        path = Path(handle.name)
        policies = load_policies(path)
        check_cases(policies, [
            ("udp", 5000, 0), ("UDP", 0, 5002), ("udp", 0, 5003),
            ("tcp", 5001, 0), ("udp", 0, 21), ("udp", 0, 161),
        ], ["POL-9", "POL-9;POL-8", "", "", "POL-9", ""])

        for bad in ("'x'", "'10-2'", "'65535-65536'", "-1", "true", "21.5"):
            handle.seek(0)
            handle.write(policy_yaml.replace("[' 5000 - 5002 ', ' 21 ']", f"[{bad}]"))
            handle.truncate()
            handle.flush()
            try:
                load_policies(path)
            except ValueError as error:
                assert "POL-9" in str(error) and "invalid port" in str(error)
            else:
                raise AssertionError(f"Invalid YAML port accepted: {bad}")
    print("PASS: dynamic YAML policy IDs, whitespace, string ports and invalid port errors")


def performance():
    packets = main.load_packets(FP / "data" / "processed" / "unsw_clean_full.csv")
    context = {"policies": load_policies(FP / "policy.yaml")}
    start = perf_counter()
    result = check_policy(packets, context)
    elapsed = perf_counter() - start
    main.validate_stage_output("policy", result, packets["packet_id"])
    print(f"check_policy packets: {len(result):,}")
    print(f"DENY packets: {result['policy_decision'].eq('DENY').sum():,}")
    print(f"check_policy seconds: {elapsed:.6f}")
    print(f"packets per second: {len(packets) / elapsed:,.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--performance", action="store_true")
    if parser.parse_args().performance:
        performance()
    else:
        test_ports()
        test_policy()
        test_dynamic_yaml()
        print("All policy unit tests passed.")
