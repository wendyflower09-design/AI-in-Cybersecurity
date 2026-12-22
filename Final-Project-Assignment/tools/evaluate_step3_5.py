"""Run validation assertions, final benchmarks and the offline clean-room test."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from email.parser import Parser
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from evaluate_models import peak_working_set
from split_30k import DATA, FP, OUTPUT, PRIOR, RUN

import binaryClassification
import checkPolicy
import main
import multiClassClassification
import warmUp


TEMPLATE = FP / "StudentTemplates"
POLICY = FP / "policy.yaml"
TESTS = DATA / "testsets"
FRESH = RUN / "fresh_venv"
ENV = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
NAMES = ("normal", "attack", "realistic")


def logged(name, command, cwd=FP):
    with (RUN / name).open("w", encoding="utf-8") as output:
        task = subprocess.run(list(map(str, command)), cwd=cwd, env=ENV, stdout=output,
                              stderr=subprocess.STDOUT, check=False)
    task.check_returncode()
    print(f"Completed {name}", flush=True)


def benchmark(template, set_folder, prefix, output):
    args = [sys.executable, "-B", str(template / "benchmark.py")]
    for name in NAMES:
        args.extend([f"--{name}", str(set_folder / f"{prefix}{name}.csv")])
    args.extend(["--policies", str(POLICY), "--output", str(RUN / output)])
    logged(f"{output}.log", args)
    for case in NAMES:
        metadata = json.loads((RUN / output / case / "run_metadata.json").read_text())
        assert metadata["extra_files"] == [] and len(metadata["model_files"]) == 2


def old_benchmark():
    template = RUN / "old_model_copy"
    for path in (RUN / "step3_models").glob("*.joblib"):
        shutil.copyfile(path, template / path.name)
    benchmark(template, OUTPUT, "k30_val_", "bench_k30val_old")


def verify_locked():
    config = json.loads((RUN / "selection.json").read_text())
    assert binaryClassification.BINARY_THRESHOLD == config["configuration"]["binary_threshold"]
    cached = warmUp.warm_up({"policies": checkPolicy.load_policies(POLICY)})
    for domain, folder, prefix in (("raw", PRIOR, "val_"), ("k30", OUTPUT, "k30_val_")):
        for name, target in zip(NAMES, config["configuration"][f"{domain}_accuracies"]):
            path = folder / f"{prefix}{name}.csv"
            packets = main.load_packets(path)
            stages = {}
            for stage in main.PIPELINE_ORDER:
                cached["stage_results"] = stages.copy()
                stages[stage], _ = main.run_stage(stage, packets, cached, stages)
            actual = main.merge_results(packets, stages)
            verdict = pd.read_csv(path, usecols=["verdict"])["verdict"]
            accuracy = actual["final_action"].eq(verdict).mean()
            assert np.isclose(accuracy, target, rtol=0, atol=1e-12), (domain, name, accuracy, target)
            print(f"Verified {domain}/{name}: {accuracy:.8f}", flush=True)
    sample = packets.head(16)
    context = {}
    output = binaryClassification.classify_binary(sample, context)
    main.validate_stage_output("binary", output, sample["packet_id"])
    output = multiClassClassification.classify_multiclass(sample, context)
    main.validate_stage_output("multiclass", output, sample["packet_id"])
    for key in ("binary_model", "multiclass_model"):
        assert context[key].named_steps["classifier"].n_jobs == config["n_jobs"]
        assert context[key].named_steps["columns"].get_feature_names_out().tolist() == config["features"]
    print("Saved models load and predict in a new process, including without warm_up.", flush=True)


def final_evaluation():
    names = {"realistic": TESTS / "realistic.csv", "attack": TESTS / "attack.csv",
             "k30_val_realistic": OUTPUT / "k30_val_realistic.csv",
             "k30_val_attack": OUTPUT / "k30_val_attack.csv"}
    for name, path in names.items():
        for task, script in (("binary", "binaryClassification.py"), ("multiclass", "multiClassClassification.py")):
            logged(f"{task}_{name}.log", [sys.executable, "-B", TEMPLATE / script,
                                          "--input", path, "--policies", POLICY])
    benchmark(TEMPLATE, TESTS, "", "bench_final")
    benchmark(TEMPLATE, OUTPUT, "k30_val_", "bench_k30val")
    context = warmUp.warm_up({})
    categories = multiClassClassification.ATTACK_CATEGORIES
    diagnostics = {}
    for name, path in names.items():
        truth = pd.read_csv(path, usecols=["attack_cat", "verdict", "sttl"])
        standalone = multiClassClassification.classify_multiclass(main.load_packets(path), context)
        benchmark_dir = RUN / ("bench_k30val" if name.startswith("k30_") else "bench_final")
        out = pd.read_csv(benchmark_dir / name.rsplit("_", 1)[-1] / "predictions.csv")
        dropped = out["final_action"].eq("DROP")
        incorrect = dropped & truth["verdict"].eq("PERMIT")
        diagnostics[name] = {
            "category_labels": categories,
            "confusion_matrix": confusion_matrix(truth["attack_cat"], standalone["attack_cat_pred"],
                                                 labels=categories).tolist(),
            "drop_rows": int(dropped.sum()),
            "drop_without_attack_category": int(
                (dropped & ~out["attack_cat_pred"].isin(categories[1:])).sum()
            ),
            "drop_changed_from_standalone_normal": int(
                (dropped & standalone["attack_cat_pred"].eq("Normal")).sum()
            ),
            "incorrect_drop_by_sttl": {
                str(key): int(count) for key, count in truth.loc[incorrect, "sttl"].value_counts().items()
            },
        }
    (RUN / "final_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")


def profile():
    code = main.main(["--input", str(TESTS / "realistic.csv"), "--policies", str(POLICY),
                      "--output", str(RUN / "memory_profile")])
    if code:
        raise SystemExit(code)
    peak = peak_working_set()
    print(f"Windows process PeakWorkingSetSize: {peak} bytes ({peak / 2**20:.2f} MiB)", flush=True)


def name_key(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def prepare_fresh():
    subprocess.run([sys.executable, "-B", "-m", "venv", str(FRESH)], env=ENV, check=True)
    wheelhouse = FRESH / "wheelhouse"
    wheelhouse.mkdir()
    cache = Path(subprocess.check_output([sys.executable, "-B", "-m", "pip", "cache", "dir"],
                                         text=True).strip()) / "http-v2"
    wanted = {name_key(d.metadata["Name"]): d.version for d in distributions()
              if name_key(d.metadata["Name"]) != "pip"}
    found = set()
    tags_supported = {"py3-none-any", "cp312-cp312-win_amd64", "py3-none-win_amd64"}
    for body in sorted(cache.rglob("*.body")):
        if not zipfile.is_zipfile(body):
            continue
        with zipfile.ZipFile(body) as archive:
            wheel = next((name for name in archive.namelist() if name.endswith(".dist-info/WHEEL")), None)
            if wheel is None:
                continue
            stem = wheel.split("/", 1)[0].removesuffix(".dist-info")
            package, version = stem.rsplit("-", 1)
            key = name_key(package)
            if wanted.get(key) != version or key in found:
                continue
            tags = set(Parser().parsestr(archive.read(wheel).decode("utf-8")).get_all("Tag", []))
            compatible = tags & tags_supported
            if not compatible:
                continue
            tag = ("py2.py3-none-any" if "py2-none-any" in tags and "py3-none-any" in tags
                   else sorted(compatible)[0])
        shutil.copyfile(body, wheelhouse / f"{stem}-{tag}.whl")
        found.add(key)
    if found != wanted.keys():
        raise RuntimeError(f"Missing offline wheels: {sorted(wanted.keys() - found)}")
    logged("fresh_install.log", [FRESH / "Scripts/python.exe", "-B", "-m", "pip", "install",
                                  "--no-index", "--find-links", wheelhouse, "-r",
                                  TEMPLATE / "requirements.txt"])


def fresh_run():
    clone = FRESH / "submission"
    shutil.copytree(TEMPLATE, clone)
    executable = FRESH / "Scripts/python.exe"
    logged("fresh_pip_check.log", [executable, "-B", "-m", "pip", "check"])
    logged("fresh_run.log", [executable, "-B", clone / "main.py", "--input",
                            TESTS / "realistic_small.csv", "--policies", POLICY,
                            "--output", RUN / "fresh_pipeline"], cwd=clone)
    metadata = json.loads((RUN / "fresh_pipeline/run_metadata.json").read_text())
    assert metadata["packets"] == 4000 and metadata["extra_files"] == [] and len(metadata["model_files"]) == 2


if __name__ == "__main__":
    modes = {"verify": verify_locked, "evaluate": final_evaluation, "profile": profile,
             "old": old_benchmark, "prepare-fresh": prepare_fresh, "fresh": fresh_run}
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=modes)
    modes[parser.parse_args().mode]()
