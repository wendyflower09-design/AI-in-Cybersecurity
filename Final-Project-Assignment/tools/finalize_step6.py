"""Record the frozen configuration, then perform the sole final benchmark."""

import ast
import csv
import hashlib
import re
import subprocess
from pathlib import Path
from time import perf_counter

from eval_step6 import (ENV, FP, RUN, ST, TESTS, VALIDATION, final_benchmark, historical,
                        invoke, official, read, run_worker, save)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    git = ["git", "-c", f"safe.directory={FP.as_posix()}"]
    main_source = (ST / "main.py").read_text(encoding="utf-8")
    git_main = subprocess.check_output([*git, "show", "HEAD:StudentTemplates/main.py"],
                                       cwd=FP).decode().replace("\r\n", "\n")
    start = "# ============================== STUDENT CONFIG"
    end = "# ============================ END STUDENT CONFIG"
    assert main_source.split(start)[0] == git_main.split(start)[0]
    assert main_source.split(end)[1] == git_main.split(end)[1]
    for name in ("binaryClassification", "multiClassClassification", "generateIOCReport", "checkPolicy",
                 "benchmark", "warmUp"):
        current = (ST / f"{name}.py").read_text(encoding="utf-8")
        original = subprocess.check_output([*git, "show", f"HEAD:StudentTemplates/{name}.py"],
                                           cwd=FP).decode().replace("\r\n", "\n")
        tree, old = ast.parse(current), ast.parse(original)
        assert ast.get_docstring(tree) == ast.get_docstring(old), name
        marker = 'if __name__ == "__main__":'
        if marker in original:
            assert current.split(marker)[1] == original.split(marker)[1], name
        before = {n.name: ast.dump(n.args) for n in old.body
                  if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
        after = {n.name: ast.dump(n.args) for n in tree.body
                 if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
        # Step 2 previously changed the annotation of the optional helper.
        assert all(after[k] == v for k, v in before.items() if k != "flag_violation"), name
        if name == "benchmark":
            assert current == original
    hashes = read(FP / "runs/step4/netid_migration.json")["renamed_with_unchanged_sha256"]
    models = {}
    for file in sorted(ST.glob("*.joblib")):
        assert re.fullmatch(r"xh3119_(binaryClassification|multiClassClassification)_[A-Za-z0-9-]+\.joblib",
                            file.name)
        assert file.stat().st_size <= 12_000_000
        models[file.name] = {"bytes": file.stat().st_size, "sha256": digest(file)}
        assert models[file.name]["sha256"] == hashes[f"StudentTemplates/{file.name}"]
    assert len(models) == 2
    assert {f.name for f in ST.iterdir()} == {
        "main.py", "checkPolicy.py", "binaryClassification.py", "multiClassClassification.py",
        "generateIOCReport.py", "warmUp.py", "helpers.py", "features.py", "benchmark.py",
        "requirements.txt", *models,
    }
    subprocess.run([*git, "diff", "--check"], cwd=FP, check=True)
    return {"config": main_source[main_source.index(start):main_source.index(end)+len(end)],
            "models": models, "submission_sha256": {f.name: digest(f) for f in ST.iterdir()}}


def experiments():
    search = read(RUN / "search.json")
    rows = []

    def append(name, metrics, efficiency, decision, reason):
        rows.append([len(rows), name, f"{metrics['detection']:.8f}", f"{metrics['ioc']:.8f}",
                     f"{metrics['detection']+metrics['ioc']:.8f}", efficiency, decision, reason])

    def measured(folder, name, decision, reason):
        result = read(RUN / folder / "evaluation.json")
        summary = " / ".join(
            f"{domain}: {v['pps']:.0f} pps, {v['cpu']:.3f} CPU s, {v['cpu_pct']:.1f}%, "
            f"{v['peak_bytes']/2**20:.1f} MiB" for domain, v in result["efficiency"].items()
        )
        append(name, result["combined"], summary, decision, reason)

    measured("baseline", "Step 4 baseline", "reference", "Unmodified full pipeline")
    append("Two-fold class-prior calibration", search["bias"], "cached validation probabilities",
           "adopt", "Both held-out folds and the merged proposal improved")
    append("Strict 20% impact refresh", search["impact"], "same inference; proxy replay",
           "reject", "Removing Backdoor alternatives lowered the objective by 0.223 at matched thresholds")
    append("Threshold grid; retain prior impact mapping", search["best"], "cached validation probabilities",
           "adopt", "Best objective on the bounded grid; binary .90 and multiclass .65")
    append("Re-scan 20% impact mapping at locked thresholds", search["final_strict_rescan"],
           "same inference; proxy replay", "reject", "Removal still reduced IOC proxy")
    measured("candidate4", "Trim unused IOC batch stats; four threads", "partial",
             "Adopt IOC cleanup; four threads remain the throughput reference")
    measured("candidate1", "One inference thread", "reject", "Lowest CPU, largest throughput loss")
    measured("candidate2", "Two inference threads", "adopt", "Balances throughput and lower CPU occupancy")
    measured("ablation_no_link", "Remove binary-to-multiclass linkage", "reject",
             "Diagnostic only; binary DROP must carry an attack category")
    measured("ablation_no_skip", "Run classifiers on DENY too", "reject",
             "Diagnostic only; no outcome gain justifies extra inference")
    with (RUN / "experiments.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([
            ["id", "change", "detection", "ioc", "objective", "efficiency", "decision", "reason"], *rows
        ])


def main():
    assert not (RUN / "final_benchmark").exists(), "This benchmark is a one-time run."
    experiments()
    import binaryClassification
    import multiClassClassification
    t = perf_counter()
    binary = binaryClassification.load_model()
    first = perf_counter() - t
    t = perf_counter()
    multi = multiClassClassification.load_model()
    second = perf_counter() - t
    assert binary.named_steps["classifier"].n_jobs == multi.named_steps["classifier"].n_jobs == 2
    save(RUN / "load_profile.json", {"first_binary_load_s": first, "subsequent_multiclass_load_s": second,
                                    "inference_threads": 2})
    folder = RUN / "regression_locked"
    n = official(VALIDATION["course"]["realistic"], folder, RUN / "regression_locked.log")
    assert (folder / "predictions.csv").read_bytes() == (
        RUN / "candidate2/course/realistic/predictions.csv"
    ).read_bytes()
    lock = audit()
    lock["regression_entries"] = n
    save(RUN / "frozen_configuration.json", lock)
    final_benchmark()
    historical()
    fresh = RUN / "fresh_venv/Scripts/python.exe"
    invoke([fresh, "-B", "-m", "pip", "check"], RUN / "fresh_pip_check.log")
    run_worker(TESTS["realistic"], RUN / "fresh_pipeline", python=fresh)
    identical = {
        name: digest(RUN / "fresh_pipeline" / name)
        for name in ("predictions.csv", "ioc_report.json")
    }
    for name, checksum in identical.items():
        assert checksum == digest(RUN / "final_benchmark/realistic" / name)
    assert read(RUN / "fresh_pipeline/run_metadata.json")["extra_files"] == []
    assert audit()["submission_sha256"] == lock["submission_sha256"]
    save(RUN / "fresh_reproduction.json", {"identical": identical, "metadata": "normalized separately",
                                           "extra_files": []})
    print("Frozen benchmark, official runs and fresh environment reproduction passed.", flush=True)


if __name__ == "__main__":
    main()
