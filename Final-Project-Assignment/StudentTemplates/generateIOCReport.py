"""
generateIOCReport.py - Task: IOC report

Generate the IOC report from the results of policy checking and both classifications.
The required report format is described in the assignment README, under "IOC report format".
Write one .json file holding a JSON array, with one entry per DROP or DENY packet.

main.py calls generate_report() once, after all three stages, with `results`:
one row per packet, sorted by packet_id, with these columns:

    packet_id                        0..N-1 in input-file order
    <all original input columns>     (no `label`, `attack_cat` or `verdict`)
    policy_decision                  "DENY" / "ALLOW"
    violated_policy, policy_reason   ";"-separated, "" if none
    binary_pred                      0 / 1   (missing if the stage skipped the packet)
    binary_confidence                [0, 1] or NaN
    binary_action                    "PERMIT" / "DROP" / ""
    attack_cat_pred                  attack category (missing if skipped)
    multiclass_confidence            [0, 1] or NaN
    multiclass_action                "PERMIT" / "DROP" / ""
    final_action                     "DENY" / "PERMIT" / "DROP"

`context` is the shared dictionary built by main.py and warmUp.py.

Run this module on its own to check that your report can be read by the grader. 
It runs your whole pipeline through main.py, exactly as grading does, then checks every entry of the report against the required format (the same rules as grading) and checks that the report agrees with your own predictions.csv.
This is not a grade on the quality of your report: the IOC report quality is graded only on the portal.
    
    python generateIOCReport.py --input labelled.csv --policies policy.yaml --output reportCheck
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Folder of your submission. Trained models are saved here, next to the template files.
# Load this task's model files by their uploaded names, e.g. MODELS_DIR / "abc123_generateIOCReport_llm.gguf".
# If your approach uses trained models, see the rules in warmUp.py.
SUBMISSION_DIR = Path(__file__).parent
MODELS_DIR = SUBMISSION_DIR


_REPORT_NAME = "ioc_report.json"
_SEVERITY = {
    "Exploits": "high", "Backdoor": "high", "Shellcode": "high", "Worms": "high",
    "Fuzzers": "medium", "Generic": "medium",
    "Analysis": "low", "Reconnaissance": "low", "Normal": "low",
}
_PORT_SERVICES = {
    "tcp": {20: "FTP data", 21: "FTP", 22: "SSH", 25: "SMTP", 53: "DNS",
            80: "HTTP", 110: "POP3", 111: "RPC", 139: "SMB", 143: "IMAP",
            443: "HTTPS", 445: "SMB", 587: "SMTP submission", 993: "IMAPS",
            995: "POP3S", 3389: "RDP", 8080: "alternate HTTP"},
    "udp": {53: "DNS", 67: "DHCP", 68: "DHCP", 69: "TFTP", 111: "RPC",
            123: "NTP", 137: "NetBIOS", 161: "SNMP", 162: "SNMP traps"},
}
_IMPACTS = {
    "Analysis": "probing may identify weaknesses for later intrusion, while service exploitation or an existing backdoor could give remote control",
    "Backdoor": "remote control or service exploitation could compromise the host, while probes may reveal weaknesses",
    "Exploits": "a service flaw could let an attacker run code or gain unauthorized access",
    "Fuzzers": "malformed input could crash the service or expose a vulnerability",
    "Generic": "abuse of a protocol or cryptographic implementation could expose data or interrupt service",
    "Normal": "this is a low-risk anomaly that needs manual review before it can be attributed to an attack",
    "Reconnaissance": "an observer could map reachable hosts and open services for a later intrusion",
    "Shellcode": "injected code could run on the destination and compromise the service",
    "Worms": "self-propagation may infect other hosts, or a service flaw may let an attacker compromise the destination",
}
_NEXT_STEPS = {
    "Analysis": "review flows from {src} and look for repeated probes or errors in the service logs on {dst}",
    "Backdoor": "check endpoint events on {dst} for persistence and unexpected connections from {src}",
    "Exploits": "inspect service and process logs on {dst} for {dst_port}, and verify the service patch level",
    "Fuzzers": "correlate errors and restarts on {dst} with traffic from {src} to {dst_port}",
    "Generic": "review protocol errors or authentication failures on {dst} for {dst_port} and compare with flows from {src}",
    "Normal": "compare this flow from {src} to {dst} with expected activity before escalating",
    "Reconnaissance": "check firewall logs for other destinations or ports probed by {src}, starting with {dst}",
    "Shellcode": "inspect endpoint alerts and unexpected child processes on {dst} after connections from {src}",
    "Worms": "check {src} for similar outbound connections and isolate it if endpoint evidence confirms infection",
}
_IMPACT_COVERAGE = {
    "Analysis": ("Analysis", "Backdoor", "Exploits"),
    "Backdoor": ("Backdoor", "Analysis", "Exploits"),
    "Worms": ("Worms", "Exploits"),
}
_TRAFFIC_COLUMNS = ("srcip", "dstip", "proto", "timestamp")


def _ioc_port(value):
    """Use the checker semantics, without changing the policy-stage parser."""
    text = str(value).strip()
    try:
        number = int(text, 0)
    except ValueError:
        try:
            parsed = float(text)
        except ValueError:
            return "-"
        if not parsed.is_integer():
            return "-"
        number = int(parsed)
    return number if 0 <= number <= 65535 else "-"


def _map_unique(values, convert):
    return values.map({value: convert(value) for value in values.unique()})


def _port_phrase(port):
    return "no port" if port == "-" else f"port {port}"


def _service_name(label, protocol, src_port, dst_port):
    if label and label != "-":
        return label
    known = _PORT_SERVICES.get(protocol.casefold(), {})
    hint = known.get(dst_port) or known.get(src_port)
    return f"{hint} (port hint)" if hint else "no identified service"


def _numeric_text(series, spec):
    numeric = pd.to_numeric(series, errors="coerce").replace([float("inf"), -float("inf")], float("nan"))
    if series.name in ("dbytes", "dur"):
        numeric = numeric.mask(numeric.eq(0))
    if series.name == "dur":
        spec = ".2f"
    return _map_unique(numeric.dropna(), lambda value: format(value, spec)).reindex(series.index).fillna("")


def _drop_summary(category, src, dst, src_port, dst_port, protocol, service, sent,
                  received, duration):
    src = next(iter(str(src).split(maxsplit=1)), "unknown")
    dst = next(iter(str(dst).split(maxsplit=1)), "unknown")
    proto = next(iter(str(protocol).upper().split(maxsplit=1)), "unknown")
    sent = next(iter(str(sent).split(maxsplit=1)), "")
    sent_fact = f"{sent} bytes sent" if sent else "source byte count unavailable"
    core = (f"Dropped as {category}: {sent_fact} over {proto} from {src} "
            f"({_port_phrase(src_port)}) to {dst} ({_port_phrase(dst_port)})")
    facts = f"{core} with {service}"
    reply = f", {received} reply bytes" if received and received != "0" else ""
    elapsed = f", duration {duration} s" if duration else ""
    next_step = _NEXT_STEPS.get(category, _NEXT_STEPS["Normal"]).format(
        src=src, dst=dst, dst_port=_port_phrase(dst_port)
    )
    tail = f" Likely impact: {_IMPACTS.get(category, _IMPACTS['Normal'])}. Next step: {next_step}."
    for optional in (reply + elapsed, reply):
        summary = facts + optional + "." + tail
        if len(summary.split()) <= 55:
            return summary
    summary = facts + "." + tail
    if len(summary.split()) <= 65:
        return summary
    return core + "." + tail


def generate_report(results: pd.DataFrame, output_dir: Path, context: dict) -> list[Path]:
    """Write the IOC report into output_dir and return the paths of the files written."""
    import json

    class _OneShotEncoder(json.JSONEncoder):
        def iterencode(self, value, _one_shot=False):
            # The standard encoder can serialize this compact array in one pass.
            return super().iterencode(value, _one_shot=True)

    flagged = results.loc[results["final_action"].isin(("DROP", "DENY"))]
    path = output_dir / _REPORT_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    if not flagged.empty:
        flagged = flagged.sort_values("packet_id", kind="stable").reset_index(drop=True)
        ip_src, ip_dst, protocols, timestamps = (
            flagged[name].astype("string").str.strip().tolist() for name in _TRAFFIC_COLUMNS
        )
        port_src, port_dst = (
            _map_unique(flagged[name].astype("string").fillna(""), _ioc_port)
            for name in ("sport", "dsport")
        )
        drop = flagged["final_action"].eq("DROP")
        if drop.any():
            services = flagged.loc[drop, "service"].astype("string").str.strip().fillna("")
            sent = _numeric_text(flagged.loc[drop, "sbytes"], ",.0f")
            received = _numeric_text(flagged.loc[drop, "dbytes"], ",.0f")
            duration = _numeric_text(flagged.loc[drop, "dur"], ",.3f")
            drop_extras = iter(zip(services, sent, received, duration, strict=True))
        for action, index, src, dst, sport, dport, proto, timestamp, category, rule, reason in zip(
            flagged["final_action"], flagged["packet_id"].tolist(), ip_src, ip_dst,
            port_src.tolist(), port_dst.tolist(), protocols, timestamps, flagged["attack_cat_pred"],
            flagged["violated_policy"], flagged["policy_reason"], strict=True,
        ):
            traffic = {"type": "network-traffic", "src_ip": src, "dst_ip": dst, "src_port": sport,
                       "dst_port": dport, "protocol": proto, "timestamp": timestamp, "packet_index": int(index)}
            if action == "DENY":
                category, severity, summary = None, "high", reason
            else:
                label, sent, received, duration = next(drop_extras)
                summary = _drop_summary(category, src, dst, sport, dport, proto,
                                        _service_name(label, proto, sport, dport), sent,
                                        received, duration)
                rule, severity = None, _SEVERITY[category]
            indicator = {"type": "indicator", "category": category, "policy_rule": rule,
                         "severity": severity, "summary": summary}
            entries.append({"verdict": action.lower(), "stix": {"type": "bundle",
                                                                 "objects": [traffic, indicator]}})
    with path.open("w", encoding="utf-8") as output:
        json.dump(entries, output, cls=_OneShotEncoder, allow_nan=False,
                  ensure_ascii=False, separators=(",", ":"))
    return [path]


if __name__ == "__main__":
    import ipaddress
    import json
    import re
    import sys

    import main
    import multiClassClassification

    parser = argparse.ArgumentParser(description="Run your pipeline and check that the IOC report it writes is well formed")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--policies", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    # The format rules grading applies to every entry.
    ENTRY_KEYS = {"verdict", "stix"}
    TRAFFIC_KEYS = {"type", "src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp", "packet_index"}
    INDICATOR_KEYS = {"type", "category", "policy_rule", "severity", "summary"}
    TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")
    POLICY_RULE_PATTERN = re.compile(r"^POL-\d+(;POL-\d+)*$")
    CATEGORIES = set(multiClassClassification.ATTACK_CATEGORIES) | {"Backdoors"}
    NO_PORT = "-"
    DROP_SEVERITY = {"Exploits": "high", "Backdoor": "high", "Shellcode": "high", "Worms": "high",
                     "Fuzzers": "medium", "Generic": "medium", "Analysis": "low", "Reconnaissance": "low", "Normal": "low"}
    SHOWN_PROBLEMS = 5

    def as_port(value):
        """A port column value as an int from 0 to 65535 (decimal, hexadecimal such as 0x000b, or 80.0), or "-" otherwise.

        "-" and any value that is not a whole number from 0 to 65535 after conversion (such as 0x20205321) mean "no port".
        """
        text = str(value).strip()
        try:
            number = int(text, 0)
        except ValueError:
            try:
                parsed = float(text)
            except ValueError:
                return NO_PORT
            if not parsed.is_integer():
                return NO_PORT
            number = int(parsed)
        return number if 0 <= number <= 65535 else NO_PORT

    def packet_key(timestamp, src_ip, src_port, dst_ip, dst_port, protocol):
        values = (timestamp, src_ip, as_port(src_port), dst_ip, as_port(dst_port), protocol)
        return tuple(str(value).strip().lower() for value in values)

    def is_ip(value):
        try:
            ipaddress.ip_address(value)
            return True
        except ValueError:
            return False

    def is_port(value):
        return type(value) is int and 0 <= value <= 65535

    def entry_problem(entry, no_port_keys):
        """The first format problem in one entry, or None if it is valid.

        no_port_keys holds the packets whose sport or dsport is "-" or not a valid port: only there may a port be the string "-".
        """
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            return "entry must have exactly the keys verdict and stix"
        if entry["verdict"] not in ("drop", "deny"):
            return f"verdict must be 'drop' or 'deny', got {entry['verdict']!r}"
        stix = entry["stix"]
        if not isinstance(stix, dict) or set(stix) != {"type", "objects"} or stix["type"] != "bundle":
            return "stix must be a bundle with the keys type and objects"
        objects = stix["objects"]
        if not isinstance(objects, list) or len(objects) != 2:
            return "stix.objects must hold one network-traffic and one indicator object"
        traffic, indicator = objects
        if not isinstance(traffic, dict) or set(traffic) != TRAFFIC_KEYS or traffic["type"] != "network-traffic":
            return f"first object must be network-traffic with the keys {sorted(TRAFFIC_KEYS)}"
        if not is_ip(traffic["src_ip"]) or not is_ip(traffic["dst_ip"]):
            return "src_ip and dst_ip must be IP addresses"
        for name in ("src_port", "dst_port"):
            if traffic[name] == NO_PORT:
                key = packet_key(traffic["timestamp"], traffic["src_ip"], traffic["src_port"], traffic["dst_ip"], traffic["dst_port"], traffic["protocol"])
                if key not in no_port_keys:
                    return f'{name} may be "-" only for a packet whose {"sport" if name == "src_port" else "dsport"} column is - or not a valid port'
            elif not is_port(traffic[name]):
                return f'{name} must be an integer from 0 to 65535, or "-" when the column is - or not a valid port'
        if not isinstance(traffic["protocol"], str) or not traffic["protocol"]:
            return "protocol must be a non-empty string"
        if not isinstance(traffic["timestamp"], str) or not TIMESTAMP_PATTERN.match(traffic["timestamp"]):
            return "timestamp must look like 2026-10-27T00:11:34.227Z"
        if type(traffic["packet_index"]) is not int or traffic["packet_index"] < 0:
            return "packet_index must be a non-negative integer"
        if not isinstance(indicator, dict) or set(indicator) != INDICATOR_KEYS or indicator["type"] != "indicator":
            return f"second object must be indicator with the keys {sorted(INDICATOR_KEYS)}"
        category, rule = indicator["category"], indicator["policy_rule"]
        # A drop entry names the attack category; a deny entry has none, because the policy alone denied the packet.
        if entry["verdict"] == "deny":
            if category is not None:
                return f"category of a deny entry must be null (a denied packet carries no category), got {category!r}"
        elif category not in CATEGORIES:
            return f"category of a drop entry must be Normal or an attack category, got {category!r}"
        if rule is not None and not (isinstance(rule, str) and POLICY_RULE_PATTERN.match(rule)):
            return f"policy_rule must be null or look like POL-1, got {rule!r}"
        if indicator["severity"] not in ("low", "medium", "high"):
            return f"severity must be low, medium or high, got {indicator['severity']!r}"
        if not isinstance(indicator["summary"], str) or not indicator["summary"].strip():
            return "summary must be a non-empty string"
        if entry["verdict"] == "deny" and rule is None:
            return "a deny entry must name its policy_rule"
        if entry["verdict"] == "drop" and rule is not None:
            return "a drop entry must have a null policy_rule"
        return None

    def same_category(name):
        return "Backdoor" if name == "Backdoors" else name

    def expected_severity(verdict, category):
        return "high" if verdict == "deny" else DROP_SEVERITY.get(category, "low")

    def rule_set(rule):
        return frozenset(str(rule).split(";")) if rule else frozenset()

    def show(title, problems, total):
        """One line per check: how many entries pass, and the first few that do not."""
        print(f"{title:<28} {total - len(problems)} of {total} correct")
        for problem in problems[:SHOWN_PROBLEMS]:
            print(f"    {problem}")
        if len(problems) > SHOWN_PROBLEMS:
            print(f"    ... and {len(problems) - SHOWN_PROBLEMS} more")

    # 1. Your whole pipeline, run exactly as grading runs it.
    exit_code = main.main(["--input", str(args.input), "--policies", str(args.policies), "--output", str(args.output)])
    if exit_code:
        sys.exit(exit_code)
    metadata = json.loads((args.output / "run_metadata.json").read_text(encoding="utf-8"))
    # Like grading: the first .json path generate_report() returned, else any other .json file in the output folder.
    candidates = [Path(path) for path in metadata.get("report_files", [])] + sorted(args.output.glob("*.json"))
    report_paths = [path for path in candidates if path.suffix.lower() == ".json" and path.name != "run_metadata.json" and path.is_file()]
    if not report_paths:
        sys.exit("\nNo IOC report: generate_report() must write a .json file to output_dir and return its path. An unreadable report scores zero.")
    report_path = report_paths[0]
    print(f"\nChecking {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        sys.exit(f"The report is not valid JSON ({error}). An IOC report that cannot be parsed scores zero.")
    if not isinstance(report, list) or not report:
        sys.exit("The report must be a non-empty JSON array of entries.")

    packets = main.load_packets(args.input)
    no_port_keys = {
        packet_key(row["timestamp"], row["srcip"], row["sport"], row["dstip"], row["dsport"], row["proto"])
        for row in packets.to_dict("records")
        if as_port(row["sport"]) == NO_PORT or as_port(row["dsport"]) == NO_PORT
    }

    # 2. Format, with the same rules as grading.
    print("\nFormat (the same rules as grading):")
    problems = [f"entry {position}: {problem}" for position, entry in enumerate(report) if (problem := entry_problem(entry, no_port_keys))]
    show("valid entries", problems, len(report))
    valid = [entry for entry in report if entry_problem(entry, no_port_keys) is None]

    # 3. Against your own predictions.csv: one entry per DROP or DENY packet, with fields that follow from your results.
    predictions = pd.read_csv(args.output / "predictions.csv", keep_default_na=False)
    flagged = predictions[predictions["final_action"].isin(["DROP", "DENY"])]
    by_index = {}
    for entry in valid:
        by_index.setdefault(entry["stix"]["objects"][0]["packet_index"], entry)
    print(f"\nAgainst your own predictions.csv ({len(flagged)} DROP or DENY packets):")
    listed = set(by_index)
    expected_ids = set(flagged["packet_id"].astype(int))
    missing, extra = sorted(expected_ids - listed), sorted(listed - expected_ids)
    listing = [f"packet_id {pid}: no valid entry" for pid in missing] + [f"packet_index {pid}: listed, but this packet is PERMIT" for pid in extra]
    print(f"{'entries listed':<28} {len(expected_ids & listed)} of {len(expected_ids)} DROP/DENY packets ({len(extra)} extra)")
    for problem in listing[:SHOWN_PROBLEMS]:
        print(f"    {problem}")
    checks = {"verdict": [], "category": [], "policy_rule": [], "severity": [], "packet fields": []}
    matched = 0
    for row in flagged.to_dict("records"):
        pid = int(row["packet_id"])
        entry = by_index.get(pid)
        if entry is None:
            continue
        matched += 1
        traffic, indicator = entry["stix"]["objects"]
        verdict = row["final_action"].lower()
        if entry["verdict"] != verdict:
            checks["verdict"].append(f"packet_id {pid}: verdict {entry['verdict']!r}, but final_action is {row['final_action']}")
        predicted = same_category(row["attack_cat_pred"]) if row["attack_cat_pred"] != "" else None
        category = indicator["category"]
        # The category is the predicted attack category on a drop entry. A deny entry's is always null, which the format
        # check above already requires.
        if verdict == "deny":
            pass
        elif predicted is None:
            checks["category"].append(f"packet_id {pid}: category {category!r}, but the packet was not classified")
        elif same_category(category) != predicted:
            checks["category"].append(f"packet_id {pid}: category {category!r}, but attack_cat_pred is {predicted!r}")
        wanted_rule = rule_set(row["violated_policy"]) if verdict == "deny" else frozenset()
        if rule_set(indicator["policy_rule"]) != wanted_rule:
            checks["policy_rule"].append(f"packet_id {pid}: policy_rule {indicator['policy_rule']!r}, but violated_policy is {row['violated_policy']!r}")
        if indicator["severity"] != expected_severity(entry["verdict"], same_category(category)):
            checks["severity"].append(f"packet_id {pid}: severity {indicator['severity']!r} does not follow the README table for a {entry['verdict']} {category} entry")
        packet = packets.iloc[pid]
        fields = {"src_ip": str(packet["srcip"]), "dst_ip": str(packet["dstip"]), "protocol": str(packet["proto"]), "timestamp": str(packet["timestamp"])}
        wrong = [name for name, value in fields.items() if str(traffic[name]) != value.strip()]
        wrong += [name for name, column in (("src_port", "sport"), ("dst_port", "dsport")) if traffic[name] != as_port(packet[column])]
        if wrong:
            checks["packet fields"].append(f"packet_id {pid}: {', '.join(wrong)} do not match the input row")
    for title, found in checks.items():
        show(title, found, matched)
    print("\nThis check is not a grade on the quality of your IOC report: it shows only that the report is well formed and "
          "consistent with your own predictions. The IOC report is graded only on the portal.")
