"""Check IOC format, fixture branches, detection parity, and summary quality."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

from audit_ioc_ports import FP, checker_port


ST = FP / "StudentTemplates"
RUN = FP / "runs" / "step4"
DATA = FP / "data"
POLICY = FP / "policy.yaml"
TEST = DATA / "testsets"
ENV = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
sys.path.insert(0, str(ST))

from generateIOCReport import _IMPACT_COVERAGE, _ioc_port, generate_report


VALIDATION = {"val_raw": DATA / "step3/val_attack.csv",
              "val_course": DATA / "step3_5/k30_val_attack.csv"}
FORMATS = {
    "normal_small": TEST / "normal_small.csv", "attack_small": TEST / "attack_small.csv",
    "realistic_small": TEST / "realistic_small.csv",
    "course_realistic": DATA / "step3_5/k30_val_realistic.csv",
    "30k": FP / "UNSW_NB15_final_project_30k.csv",
}


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run(log, script, *args):
    with (RUN / log).open("w", encoding="utf-8") as output:
        subprocess.run([sys.executable, "-B", str(ST / script), *map(str, args)],
                       cwd=ST, env=ENV, stdout=output, stderr=subprocess.STDOUT, check=True)


def format_check(name, path):
    out = RUN / f"check_{name}"
    logfile = f"check_{name}.log"
    run(logfile, "generateIOCReport.py", "--input", path, "--policies", POLICY, "--output", out)
    raw = (RUN / logfile).read_text(encoding="utf-8")
    counts = re.findall(r"^(?:valid entries|verdict|category|policy_rule|severity|packet fields)"
                        r"\s+(\d+) of (\d+) correct$", raw, re.M)
    assert len(counts) == 6 and all(a == b for a, b in counts), raw
    assert re.search(r"entries listed\s+(\d+) of \1 DROP/DENY packets \(0 extra\)", raw), raw
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["extra_files"] == []
    print(f"{name}: {counts[0][0]}/{counts[0][1]} on six checks, zero extra", flush=True)


def boundary_fixture():
    path = RUN / "boundary.csv"
    data = pd.read_csv(VALIDATION["val_course"], dtype=str, keep_default_na=False).iloc[[0] * 7].copy()
    data["packet_id"] = range(len(data))
    data[["proto", "sport", "dsport"]] = [
        ["arp", "-", "-"], ["tcp", "0x000b", "53"], ["tcp", "0x20205321", "80"],
        ["tcp", "80.0", "443"], ["tcp", "21", "110"], ["tcp", "8e1", "0b1011"],
        ["udp", "-", "0o13"],
    ]
    data.to_csv(path, index=False, encoding="utf-8")
    return path


def direct_checks(path):
    data = pd.read_csv(path, dtype=str, keep_default_na=False).drop(
        columns=["Label", "attack_cat", "verdict"], errors="ignore"
    )
    data["packet_id"] = data["packet_id"].astype(int)
    data.insert(1, "final_action", ["DROP", "DROP", "DROP", "DROP", "DENY", "DROP", "PERMIT"])
    data["attack_cat_pred"] = ["Normal", "Exploits", "Analysis", "Backdoor", "", "Normal", ""]
    data["violated_policy"] = ["", "", "", "", "POL-1;POL-4", "", ""]
    reason = ("Denied by POL-1: FTP is not allowed. TCP traffic from source port 21.;"
              "Denied by POL-4: POP3 is not allowed. TCP traffic to destination port 110.")
    data["policy_reason"] = ["", "", "", "", reason, "", ""]
    data["service"] = "-"
    out = RUN / "direct_cases"
    entry_path, = generate_report(data.iloc[::-1], out, {})
    entries = json.loads(entry_path.read_text(encoding="utf-8"))
    expected = [("-", "-"), (11, 53), ("-", 80), (80, 443), (21, 110), (80, 11)]
    assert len(entries) == len(expected)
    for i, (entry, pair) in enumerate(zip(entries, expected, strict=True)):
        traffic, indicator = entry["stix"]["objects"]
        assert traffic["packet_index"] == i and type(traffic["packet_index"]) is int
        assert (traffic["src_port"], traffic["dst_port"]) == pair
        for value in (traffic["src_port"], traffic["dst_port"]):
            assert type(value) is int or value == "-"
        if i == 4:
            assert entry["verdict"] == "deny" and indicator["policy_rule"] == "POL-1;POL-4"
            assert indicator["category"] is None and indicator["summary"] == reason
        else:
            assert entry["verdict"] == "drop"
            assert indicator["category"] == data["attack_cat_pred"].iloc[i]
            assert 20 <= len(indicator["summary"].split()) <= 80
    assert "no port" in entries[0]["stix"]["objects"][1]["summary"]
    assert "HTTPS (port hint)" in entries[3]["stix"]["objects"][1]["summary"]
    values = ["0b1011", "0o13", "1_000", "8e1", "80.", "80.0", "0x000b", "-", "0x20205321",
              "65536", float("nan"), float("inf"), None, True, 12.0, 55.2]
    assert all(_ioc_port(value) == checker_port(value) for value in values)
    empty, = generate_report(data.iloc[[-1]], out / "empty", {})
    assert json.loads(empty.read_text(encoding="utf-8")) == []
    print("Direct cases: six entries, both Normal DROPs, multi-rule DENY, port fallbacks, "
          "native ints, sort order, empty array and PERMIT exclusion passed.", flush=True)


def quality(name, input_path, output):
    frame = pd.read_csv(input_path, low_memory=False)
    entries = json.loads((output / "ioc_report.json").read_text(encoding="utf-8"))
    ids = [entry["stix"]["objects"][0]["packet_index"] for entry in entries]
    predictions = pd.read_csv(output / "predictions.csv", keep_default_na=False)
    expected = predictions.loc[predictions["final_action"].isin(("DROP", "DENY")), "packet_id"]
    assert ids == sorted(expected.tolist())
    coverage = dict.fromkeys(["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "sbytes",
                              "all_facts", "impact_phrase", "next_phrase", "category_correct",
                              "expanded_impact"], 0)
    words = []
    texts = set()
    for entry in entries:
        if entry["verdict"] != "drop":
            continue
        traffic, indicator = entry["stix"]["objects"]
        summary = indicator["summary"]
        row = frame.iloc[traffic["packet_index"]]
        category = indicator["category"]
        facts = {
            "src_ip": traffic["src_ip"] in summary, "dst_ip": traffic["dst_ip"] in summary,
            "src_port": ("no port" if traffic["src_port"] == "-" else f"port {traffic['src_port']:,}") in summary,
            "dst_port": ("no port" if traffic["dst_port"] == "-" else f"port {traffic['dst_port']:,}") in summary,
            "protocol": f"over {traffic['protocol'].upper()} from " in summary,
            "sbytes": f"{float(row['sbytes']):,.0f} bytes sent" in summary,
        }
        for field, matched in facts.items():
            coverage[field] += matched
        coverage["all_facts"] += all(facts.values())
        coverage["impact_phrase"] += "Likely impact:" in summary
        coverage["next_phrase"] += "Next step:" in summary
        coverage["category_correct"] += category == row["attack_cat"]
        coverage["expanded_impact"] += row["attack_cat"] in _IMPACT_COVERAGE.get(category, (category,))
        words.append(len(summary.split()))
        texts.add(summary)
    n = len(words)
    assert all(20 <= width <= 80 for width in words)
    return {"dataset": name, "drops": n, "denies": len(entries) - n, "unique": len(texts),
            "words": ([min(words), float(pd.Series(words).median()), max(words)] if words else []),
            "outside_20_80": 0,
            "counts": coverage, "fractions": {key: value / n if n else None for key, value in coverage.items()}}


def verify_validation():
    for name, path in VALIDATION.items():
        format_check(name, path)


def final_checks():
    boundary = boundary_fixture()
    direct_checks(boundary)
    format_check("boundary", boundary)
    for name, path in FORMATS.items():
        format_check(name, path)
    cmd = []
    for name in ("normal", "attack", "realistic"):
        cmd.extend([f"--{name}", TEST / f"{name}.csv"])
    run("benchmark_step4.log", "benchmark.py", *cmd, "--policies", POLICY, "--output", RUN / "benchmark")


def summarize():
    rows = []
    parity = {}
    keys = ["packet_id", "final_action", "attack_cat_pred"]
    for name, path in {**VALIDATION, **FORMATS}.items():
        output = RUN / f"check_{name}"
        rows.append(quality(name, path, output))
        a, b = (pd.read_csv(folder / "predictions.csv", usecols=keys, dtype=str, keep_default_na=False)
                for folder in (RUN / "before" / name, output))
        assert a.equals(b)
        parity[name] = len(a)
    by_category = {}
    for name in ("normal", "attack", "realistic"):
        output = RUN / "benchmark" / name
        past = FP / "runs" / "step3_5" / "bench_final" / name
        a, b = (pd.read_csv(folder / "predictions.csv", usecols=keys, dtype=str, keep_default_na=False)
                for folder in (past, output))
        assert a.equals(b)
        parity[name] = len(a)
        rows.append(quality(name, TEST / f"{name}.csv", output))
    for path in (RUN / "direct_cases/ioc_report.json", RUN / "check_val_course/ioc_report.json",
                 RUN / "check_val_raw/ioc_report.json", RUN / "benchmark/realistic/ioc_report.json"):
        for entry in json.loads(path.read_text(encoding="utf-8")):
            category = entry["stix"]["objects"][1]["category"]
            picked = by_category.setdefault(category or "DENY", [])
            if len(picked) < 2:
                picked.append(entry)
    assert len(by_category) == 10 and all(len(items) == 2 for items in by_category.values())
    write_json(RUN / "samples.json", by_category)
    write_json(RUN / "quality.json", {"datasets": rows, "prediction_parity": parity})
    print(f"Prediction parity: {sum(parity.values()):,} rows in {len(parity)} runs, zero changed.", flush=True)


if __name__ == "__main__":
    commands = {"validate": verify_validation, "final": final_checks, "summarize": summarize}
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=commands)
    commands[parser.parse_args().mode]()
