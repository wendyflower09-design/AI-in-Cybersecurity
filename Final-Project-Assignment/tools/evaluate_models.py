"""Verify the locked configuration, run final tests and measure Windows memory."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


FP = Path(__file__).resolve().parents[1]
ST = FP / "StudentTemplates"
RUN = FP / "runs" / "step3"
POLICY = FP / "policy.yaml"
DATA = FP / "data"
TESTS = DATA / "testsets"
REFERENCE = FP / "UNSW_NB15_final_project_30k.csv"
sys.path.insert(0, str(ST))

import binaryClassification as binary
import checkPolicy
import features
import main
import multiClassClassification as multiclass
import warmUp


def run_logged(logname, script, *args):
    log = RUN / logname
    env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                                stdout=output, stderr=subprocess.STDOUT, env=env)
    print(log.read_text(encoding="utf-8"), end="", flush=True)
    result.check_returncode()


def verify_validation():
    selection = json.loads((RUN / "training_results.json").read_text())["selection"]
    assert binary.BINARY_THRESHOLD == selection["binary_threshold"]
    context = warmUp.warm_up({"policies": checkPolicy.load_policies(POLICY)})
    accuracies = []
    for name in ("normal", "attack", "realistic"):
        path = DATA / "step3" / f"val_{name}.csv"
        packets = main.load_packets(path)
        results = {}
        for stage in main.PIPELINE_ORDER:
            context["stage_results"] = results.copy()
            results[stage], _ = main.run_stage(stage, packets, context, results)
        actual = main.merge_results(packets, results)
        assert actual.loc[actual["final_action"].eq("DROP"), "attack_cat_pred"].isin(
            multiclass.ATTACK_CATEGORIES[1:]
        ).all()
        truth = pd.read_csv(path, usecols=["verdict"])["verdict"]
        accuracy = actual["final_action"].eq(truth).mean()
        assert np.isclose(accuracy, selection[f"{name}_accuracy"], atol=1e-12)
        accuracies.append(accuracy)
    print("Locked pipeline reproduced validation accuracies:", accuracies, flush=True)

    packets = packets.head(24).copy()
    varied = packets.iloc[[0, 0]].copy()
    varied["proto"] = [" ARP ", "arp"]
    varied["sport"] = ["0", "-"]
    varied["dsport"] = ["-", "0x000b"]
    for column in features.ZERO_IF_MISSING:
        varied[column] = [" ", np.nan]
    built = features.build_features(varied)
    assert tuple(built.columns) == features.FEATURE_COLUMNS
    assert built[list(features.PORT_COLUMNS)].isna().to_numpy().all()
    assert built[list(features.ZERO_IF_MISSING)].eq(0).to_numpy().all()
    assert built.iloc[0].equals(built.iloc[1])
    packets["proto"] = "unseen-protocol-for-smoke-test"
    standalone = {}
    first = binary.classify_binary(packets, standalone)
    second = multiclass.classify_multiclass(packets, standalone)
    main.validate_stage_output("binary", first, packets["packet_id"])
    main.validate_stage_output("multiclass", second, packets["packet_id"])
    probabilities = standalone["binary_model"].predict_proba(packets)[:, 1]
    assert np.allclose(first["binary_confidence"],
                       np.where(first["binary_pred"].eq(1), probabilities, 1 - probabilities))
    reversed_ids = packets["packet_id"].iloc[::-1]
    forced_ids = reversed_ids.iloc[::2]
    forced = pd.DataFrame({"packet_id": reversed_ids,
                           "binary_pred": reversed_ids.isin(forced_ids).astype(int)})
    standalone["stage_results"] = {"binary": forced}
    adjusted = multiclass.classify_multiclass(packets, standalone)
    should_force = adjusted["packet_id"].isin(forced_ids)
    assert adjusted.loc[should_force, "attack_cat_pred"].isin(multiclass.ATTACK_CATEGORIES[1:]).all()
    assert adjusted.loc[~should_force, "attack_cat_pred"].equals(
        second.loc[~should_force, "attack_cat_pred"]
    )
    assert multiclass.classify_multiclass(packets.iloc[:0], {}).empty
    assert binary.classify_binary(packets.iloc[:0], {}).empty
    print("Fresh-process model load, lazy loading, unknown categories, ARP parity, "
          "confidence semantics, ID alignment and empty inputs verified.", flush=True)


def diagnostic_results(inputs):
    from sklearn.metrics import confusion_matrix

    context = warmUp.warm_up({})
    results = {}
    for name, path in inputs.items():
        packets = main.load_packets(path)
        truth = pd.read_csv(path, usecols=["Label", "attack_cat", "verdict"])
        separate = multiclass.classify_multiclass(packets, context)
        matrix = confusion_matrix(truth["attack_cat"], separate["attack_cat_pred"],
                                  labels=multiclass.ATTACK_CATEGORIES)
        bench_name = ("bench_30k/realistic" if name == "30k" else f"bench_final/{name}")
        predicted = pd.read_csv(RUN / bench_name / "predictions.csv")
        dropped = predicted["final_action"].eq("DROP")
        assert predicted.loc[dropped, "attack_cat_pred"].isin(
            multiclass.ATTACK_CATEGORIES[1:]
        ).all()
        forced = predicted["binary_pred"].eq(1)
        changed = forced & separate["attack_cat_pred"].eq("Normal")
        raw = pd.read_csv(path, dtype=str, keep_default_na=False,
                          usecols=["proto", "state", "service", "ct_flw_http_mthd",
                                   "is_ftp_login", "ct_ftp_cmd", "sport", "dsport"])
        raw.index = truth.index
        label_summary = {}
        for label, mask in (("normal", truth["Label"].eq(0)), ("attack", truth["Label"].eq(1))):
            if not mask.any():
                label_summary[label] = {"rows": 0}
                continue
            stats = {"rows": int(mask.sum()),
                     "final_accuracy": float(predicted.loc[mask, "final_action"].eq(
                         truth.loc[mask, "verdict"]).mean())}
            for column in raw:
                text = raw.loc[mask, column].str.strip().str.lower()
                if column in ("proto", "state", "service"):
                    stats[column] = text.value_counts(normalize=True).head(8).to_dict()
                elif column in features.ZERO_IF_MISSING:
                    stats[column] = {"blank": float(text.eq("").mean()),
                                     "zero_or_blank": float(pd.to_numeric(text, errors="coerce")
                                                            .fillna(0).eq(0).mean())}
                else:
                    stats[column] = {"dash": float(text.eq("-").mean()),
                                     "hex": float(text.str.startswith("0x").mean())}
            label_summary[label] = stats
        results[name] = {
            "labels": multiclass.ATTACK_CATEGORIES, "confusion_matrix": matrix.tolist(),
            "drop_count": int(dropped.sum()), "drop_with_attack_category": int(dropped.sum()),
            "binary_positive_changed_from_normal": int(changed.sum()),
            "by_label": label_summary,
        }
        print(f"{name}: {dropped.sum():,} DROP rows have attack categories; "
              f"{changed.sum():,} had standalone multiclass Normal.", flush=True)
        print(pd.DataFrame(matrix, index=multiclass.ATTACK_CATEGORIES,
                           columns=multiclass.ATTACK_CATEGORIES).to_string(), flush=True)
    (RUN / "final_diagnostics.json").write_text(json.dumps(results, indent=2, allow_nan=False),
                                              encoding="utf-8")


def evaluate():
    inputs = {"realistic": TESTS / "realistic.csv", "attack": TESTS / "attack.csv", "30k": REFERENCE}
    for name, path in inputs.items():
        for module, script in (("binary", "binaryClassification.py"),
                               ("multiclass", "multiClassClassification.py")):
            run_logged(f"{module}_{name}.log", ST / script, "--input", path, "--policies", POLICY)
    run_logged("bench_final.log", ST / "benchmark.py",
               "--normal", TESTS / "normal.csv", "--attack", inputs["attack"],
               "--realistic", inputs["realistic"], "--policies", POLICY, "--output", RUN / "bench_final")
    run_logged("bench_30k.log", ST / "benchmark.py", "--realistic", REFERENCE,
               "--policies", POLICY, "--output", RUN / "bench_30k")
    diagnostic_results(inputs)


def peak_working_set():
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage"
            )
        ]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def profile():
    output = RUN / "memory_profile"
    code = main.main(["--input", str(TESTS / "realistic.csv"), "--policies", str(POLICY),
                      "--output", str(output)])
    if code:
        raise SystemExit(code)
    peak = peak_working_set()
    print(f"Windows process PeakWorkingSetSize: {peak} bytes ({peak / 2**20:.2f} MiB)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("verify", "evaluate", "profile"))
    {"verify": verify_validation, "evaluate": evaluate, "profile": profile}[parser.parse_args().mode]()
