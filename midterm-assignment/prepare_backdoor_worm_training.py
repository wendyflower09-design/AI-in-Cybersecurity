"""Offline candidate conversion and audited sampling; never executes captured data."""
import csv
import hashlib
import json
import random
import shutil
import struct
import subprocess
from collections import Counter, defaultdict, deque
from pathlib import Path

from prepare_cic17_training import FEATURES, fields_and_key, rows, write_csv

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT / "data/dataset_candidates/backdoor_worms_research"
BASE = ROOT / "data/training_18features_cic17_v1"
OUT = ROOT / "data/training_18features_backdoor_worms_v1"
OFFSET = 1600000000


def packets(path):
    """Yield timestamp (microseconds), captured frame, link type, original size."""
    with path.open("rb") as f:
        magic = f.read(4)
        f.seek(0)
        if magic == bytes.fromhex("d4c3b2a1"):
            header = f.read(24)
            link = struct.unpack("<I", header[20:24])[0]
            while head := f.read(16):
                sec, usec, cap, original = struct.unpack("<4I", head)
                yield sec * 1000000 + usec, f.read(cap), link, original
        else:
            assert magic == bytes.fromhex("0a0d0d0a")
            links = []
            while head := f.read(8):
                kind, length = struct.unpack("<II", head)
                data = f.read(length - 8)
                assert struct.unpack("<I", data[-4:])[0] == length
                if kind == 1:
                    links.append(struct.unpack("<H", data[:2])[0])
                elif kind == 6:
                    iface, hi, lo, cap, original = struct.unpack("<5I", data[:20])
                    yield (hi << 32) + lo, data[20:20 + cap], links[iface], original


def normalize_pcap(source, output, offset):
    """Use IP-layer lengths consistently; offset simulator time without changing intervals."""
    count = Counter()
    with output.open("wb") as f:
        f.write(struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 262144, 101))
        for stamp, packet, link, original in packets(source):
            count["packets"] += 1
            assert len(packet) == original, "Truncated capture requires separate handling"
            if link == 1:
                ethertype = struct.unpack("!H", packet[12:14])[0]
                if ethertype not in (0x800, 0x86DD):
                    count["non_ip_excluded"] += 1
                    continue
                packet = packet[14:]
            else:
                assert link == 0 and packet[:4] == b"\x02\x00\x00\x00"
                packet = packet[4:]
            version = packet[0] >> 4
            size = struct.unpack("!H", packet[2:4])[0] if version == 4 else 40 + struct.unpack("!H", packet[4:6])[0]
            assert len(packet) >= size
            packet = packet[:size]
            stamp += offset * 1000000
            sec, usec = divmod(stamp, 1000000)
            f.write(struct.pack("<4I", sec, usec, size, size) + packet)
            count["ip_packets"] += 1
    return dict(count)


def linux(path):
    return "/mnt/e/" + str(path.resolve()).split(":\\", 1)[1].replace("\\", "/")


def extract(folder, filename, offset):
    directory = RESEARCH / folder
    normalized = directory / "ip_layer.pcap"
    counts = normalize_pcap(directory / filename, normalized, offset)
    tools = RESEARCH / "tools/extracted"
    prefix = ["wsl", "-d", "Ubuntu", "--", "env", "LD_LIBRARY_PATH=" + linux(tools / "usr/lib/x86_64-linux-gnu")]
    # Argus appends to an existing destination; remove only our derived artifact.
    argus_path = directory / "ip_layer.argus"
    argus_path.unlink(missing_ok=True)
    subprocess.run(prefix + [linux(tools / "usr/sbin/argus"), "-X", "-S", "5", "-r", linux(normalized), "-w", linux(argus_path)], check=True)
    names = "stime ltime saddr sport daddr dport proto state dur spkts dpkts sbytes dbytes sttl dttl sload dload tcprtt synack ackdat".split()
    result = subprocess.run(prefix + [linux(tools / "usr/bin/ra"), "-X", "-n", "-u", "-p", "6", "-c", ",", "-r", linux(directory / "ip_layer.argus"), "-s"] + names, check=True, capture_output=True, text=True)
    (directory / "ip_layer_flows.csv").write_text(result.stdout, encoding="utf-8")
    return counts


def tuple_key(src, sport, dst, dport, proto):
    return (src, str(sport), dst, str(dport), proto)


def candidate_rows(folder, worm=False):
    directory = RESEARCH / folder
    services = defaultdict(set)
    for line in (directory / "zeek/conn.log").read_text().splitlines():
        z = json.loads(line)
        key = tuple_key(z["id.orig_h"], z["id.orig_p"], z["id.resp_h"], z["id.resp_p"], z["proto"])
        services[key].add(z.get("service", "-"))
        services[(key[2], key[3], key[0], key[1], key[4])].add(z.get("service", "-"))
    flows = list(csv.DictReader((directory / "ip_layer_flows.csv").open()))
    flows.sort(key=lambda r: (float(r["LastTime"]), float(r["StartTime"])))
    history = deque(maxlen=100)
    accepted, reasons = [], Counter()
    for index, r in enumerate(flows):
        key = tuple_key(r["SrcAddr"], r["Sport"], r["DstAddr"], r["Dport"], r["Proto"])
        candidates = services.get(key, set()) if r["Proto"] in ("tcp", "udp") else {"-"}
        service = next(iter(candidates)) if len(candidates) == 1 else None
        history.append((key, service))
        if worm:
            target = r["Proto"] == "udp" and r["Dport"] == "1434"
        else:
            target = r["Proto"] == "tcp" and r["SrcAddr"] == "192.168.0.128" and r["DstAddr"] == "192.168.0.170" and r["Dport"] == "4321"
        if not target:
            continue
        if service is None or any(s is None for _, s in history):
            reasons["unresolved_service_in_history"] += 1
            continue
        if service != "-":
            reasons["unexpected_application_service"] += 1
            continue
        if worm:
            # The downloaded Slammer trace uses UDP/1434, 376-byte simulated payloads.
            # Accept only complete one-direction observations, never ambiguous TCP Code Red flows.
            valid = r["State"] == "INT" and int(r["DstPkts"]) == 0 and int(r["SrcBytes"]) == 404 * int(r["SrcPkts"]) and r["sTtl"] == "32"
        else:
            # Only explicit refused reconnect attempts. Established sessions with missing
            # handshake packets are excluded instead of inventing TCP timing measurements.
            valid = r["State"] == "RST" and r["SrcPkts"] == "1" and r["DstPkts"] == "1" and r["sTtl"] == r["dTtl"] == "64"
        if not valid:
            reasons["not_verified_complete_target_pattern"] += 1
            continue
        mapping = dict(zip(FEATURES[:16], [r["Proto"], service, r["State"], r["Dur"], r["SrcPkts"], r["DstPkts"], r["SrcBytes"], r["DstBytes"], r["sTtl"], r["dTtl"] or "0", r["SrcLoad"], r["DstLoad"], r["TcpRtt"], r["SynAck"], r["AckDat"], str(sum(k[2] == key[2] and s == service for k, s in history))]))
        mapping["ct_dst_src_ltm"] = str(sum(k[0] == key[0] and k[2] == key[2] for k, _ in history))
        # Both accepted (state, sttl, dttl) cases are independently checked in train_pool.
        mapping["ct_state_ttl"] = "0"
        fields, signature = fields_and_key(mapping)
        assert all(float(fields[k]) == 0 for k in ("tcprtt", "synack", "ackdat"))
        assert service == "-"
        category = "Worms" if worm else "Backdoor"
        accepted.append((fields | {"attack_cat": category, "label": "1"}, signature, {"source": "WormDatasets_Slammer_simulated" if worm else "Edge_IIoTset_Backdoor_reconnect", "source_flow_sorted_index": index, "flow": key, "start": r["StartTime"], "end": r["LastTime"]}))
    return accepted, {"all_ip_flow_records": len(flows), "eligible_before_dedup": len(accepted), "excluded_target_records": dict(reasons)}


def main():
    assert not OUT.exists(), "Use a new version directory rather than overwrite a training dataset"
    extraction = {}
    for folder, file, offset in [("edge", "Backdoor_attack.pcap", 0), ("worm_pcap", "slammer2.pcap", OFFSET)]:
        extraction[folder] = extract(folder, file, offset)
    candidates, audits = {}, {}
    for name, folder in [("Backdoor", "edge"), ("Worms", "worm_pcap")]:
        candidates[name], audits[name] = candidate_rows(folder, name == "Worms")
    print("Candidate audit:", audits, flush=True)
    # Feature encoding check uses training features only, never held-out labels.
    encodings = defaultdict(set)
    for _, row in rows(ROOT / "data/splits_v1/train_pool.csv"):
        key = (row["state"], int(float(row["sttl"])), int(float(row["dttl"])))
        if key in (("INT", 32, 0), ("RST", 64, 64)):
            encodings[key].add(int(float(row["ct_state_ttl"])))
    assert encodings[("INT", 32, 0)] == encodings[("RST", 64, 64)] == {0}
    blocked = set()
    for partition in ("validation", "test"):
        blocked.update(fields_and_key(r)[1] for _, r in rows(ROOT / f"data/splits_v1/{partition}.csv"))
    base = [r for _, r in rows(BASE / "train_samples.csv")]
    blocked.update(fields_and_key(r)[1] for r in base)
    additions, provenance = [], []
    for category in ("Backdoor", "Worms"):
        eligible = {}
        for record, signature, source in candidates[category]:
            if signature not in blocked:
                eligible.setdefault(signature, (record, source))
        selected = random.Random("42:" + category).sample(list(eligible.items()), min(200, len(eligible)))
        for signature, (record, source) in selected:
            additions.append(record)
            provenance.append(source)
            blocked.add(signature)
        audits[category]["eligible_unique_no_overlap"] = len(eligible)
        audits[category]["selected"] = len(selected)
    assert all(audits[c]["selected"] > 0 for c in audits), "No qualified supplement"
    base_counts = Counter(r["label"] for r in base)
    normal_target = round(len(additions) * base_counts["0"] / base_counts["1"])
    reservoir, seen = [], 0
    rng = random.Random(42)
    for row_number, r in rows(ROOT / "data/splits_v1/train_pool.csv"):
        if r["label"] != "0":
            continue
        fields, signature = fields_and_key(r)
        if signature in blocked:
            continue
        blocked.add(signature)
        seen += 1
        record = fields | {"attack_cat": "Normal", "label": "0"}
        item = (record, {"source": "UNSW_existing_train_pool_normal", "source_data_row": row_number})
        if len(reservoir) < normal_target:
            reservoir.append(item)
        else:
            position = rng.randrange(seen)
            if position < normal_target:
                reservoir[position] = item
    for record, source in reservoir:
        additions.append(record)
        provenance.append(source)
    OUT.mkdir()
    combined = [(r, {"source": "existing_cic17_v1", "source_data_row": i}) for i, r in enumerate(base, 1)] + list(zip(additions, provenance))
    random.Random(42).shuffle(combined)
    write_csv(OUT / "train_samples.csv", [r for r, _ in combined])
    write_csv(OUT / "added_samples.csv", additions)
    with (OUT / "sample_manifest.jsonl").open("w", encoding="utf-8") as f:
        for number, (_, source) in enumerate(combined, 1):
            f.write(json.dumps({"training_row": number, **source}) + "\n")
    for filename in ("validation.jsonl", "validation_samples.csv"):
        shutil.copyfile(BASE / filename, OUT / filename)
    shutil.copyfile(ROOT / "prompter.py", OUT / "prompter_snapshot.txt")
    report = {"base": str(BASE.relative_to(ROOT)), "base_rows": len(base), "total_rows": len(combined), "added_class_counts": dict(Counter(r["attack_cat"] for r in additions)), "class_counts": dict(Counter(r["attack_cat"] for r, _ in combined)), "candidate_audit": audits, "pcap_normalization": extraction, "seed": 42, "active_flow_interval_seconds": 5, "byte_layer": "IP", "worm_timestamp_offset_seconds": OFFSET, "validation_unchanged": True, "limits": ["Worm supplement is simulated Slammer propagation, not real malware execution", "Backdoor supplement contains refused reconnect attempts only, not established sessions", "No guarantee of improved UNSW validation accuracy", "ct_state_ttl conversion restricted to two observed unambiguous training-feature triples; not a general converter"]}
    (OUT / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
