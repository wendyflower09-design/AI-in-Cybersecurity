"""Run and score Step 6 benchmarks using the submission entry point."""

import argparse
import csv
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import pandas as pd

from evaluate_models import peak_working_set


FP = Path(__file__).resolve().parents[1]
ST = FP / "StudentTemplates"
RUN = FP / "runs/step6"
POLICY = FP / "policy.yaml"
ENV = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
CASES = ("normal", "attack", "realistic")
VALIDATION = {
    "raw": {n: FP / f"data/step3/val_{n}.csv" for n in CASES},
    "course": {n: FP / f"data/step3_5/k30_val_{n}.csv" for n in CASES},
}
TESTS = {n: FP / f"data/testsets/{n}.csv" for n in CASES}
sys.path.insert(0, str(ST))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def invoke(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(list(map(str, args)), cwd=ST, env=ENV, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def worker(source, output, threads=None, no_link=False, no_skip=False):
    started, cpu = perf_counter(), process_time()
    import main

    if threads is not None:
        original = main.warmUp.warm_up

        def configure(context):
            context = original(context)
            for key in ("binary_model", "multiclass_model"):
                context[key].set_params(classifier__n_jobs=threads)
            return context

        main.warmUp.warm_up = configure
    if no_link:
        from multiClassClassification import classify_multiclass
        main.STAGE_SPECS["multiclass"]["func"] = lambda packets, context: classify_multiclass(
            packets, context | {"stage_results": {}}
        )
    if no_skip:
        main.SKIP_CLASSIFICATION_FOR_DENIED = False
    code = main.main(["--input", str(source), "--policies", str(POLICY), "--output", str(output)])
    if code:
        raise SystemExit(code)
    elapsed, used = perf_counter() - started, process_time() - cpu
    save(output / "process_metrics.json", {"wall": elapsed, "cpu": used, "cpu_pct": 100 * used / elapsed,
                                          "peak_bytes": peak_working_set()})


def run_worker(source, output, threads=None, *, no_link=False, no_skip=False, python=sys.executable):
    args = [python, "-B", Path(__file__).resolve(), "worker", source, output]
    if threads is not None:
        args.extend(["--threads", threads])
    if no_link:
        args.append("--no-link")
    if no_skip:
        args.append("--no-skip")
    invoke(args, output / "pipeline.log")


def score(source, output):
    from generateIOCReport import _IMPACT_COVERAGE

    truth = pd.read_csv(source, usecols=["verdict", "attack_cat"], keep_default_na=False)
    truth["attack_cat"] = truth["attack_cat"].str.strip().replace({"Backdoors": "Backdoor", "": "Normal"})
    predictions = pd.read_csv(output / "predictions.csv", keep_default_na=False).sort_values("packet_id")
    assert predictions["packet_id"].tolist() == list(range(len(truth)))
    verdicts = predictions["final_action"].to_numpy()
    expected = set(predictions.loc[predictions["final_action"].ne("PERMIT"), "packet_id"])
    seen, earned, predicted_drops, correct_categories = set(), 0., 0, 0
    union = set(truth.index[truth["verdict"].isin(("DROP", "DENY"))])
    labels = truth[["verdict", "attack_cat"]].to_records(index=False)
    for entry in read(output / "ioc_report.json"):
        traffic, indicator = entry["stix"]["objects"]
        pid = traffic["packet_index"]
        assert pid not in seen and entry["verdict"].upper() == verdicts[pid]
        seen.add(pid)
        action, category = labels[pid].tolist()
        if entry["verdict"] == "drop":
            predicted_drops += 1
            predicted = indicator["category"]
            correct_categories += predicted == category
            if action == "DROP":
                earned += .5 * (predicted == category) + .5 * (
                    category in _IMPACT_COVERAGE.get(predicted, (predicted,))
                )
        elif action == "DENY":
            earned += 1.
    assert seen == expected
    true_deny = truth["verdict"].eq("DENY")
    predicted_deny = predictions["final_action"].eq("DENY")
    tp = int((true_deny & predicted_deny).sum())
    denominator = len(union | seen)
    return {"packets": len(truth), "correct": int((verdicts == truth["verdict"]).sum()),
            "accuracy": float((verdicts == truth["verdict"]).mean()),
            "ioc": earned / denominator if denominator else 1., "ioc_union": denominator,
            "ioc_credit": earned, "drop": predicted_drops, "drop_category_correct": correct_categories,
            "deny_precision": tp / int(predicted_deny.sum()) if predicted_deny.any() else 1.,
            "deny_recall": tp / int(true_deny.sum()) if true_deny.any() else 1.}


def weighted(rows):
    return {"detection": sum(w * rows[n]["accuracy"] for n, w in zip(CASES, (15, 15, 30))),
            "ioc": sum(w * rows[n]["ioc"] for n, w in zip(CASES, (5, 10, 15)))}


def combine(domains):
    return {key: .3 * domains["raw"][key] + .7 * domains["course"][key]
            for key in ("detection", "ioc")}


def medians(outputs):
    runs = []
    for path in outputs:
        meta = read(path / "run_metadata.json")
        assert meta["extra_files"] == []
        timing = meta["timings_seconds"]
        runs.append(timing | read(path / "process_metrics.json")
                    | {"pps": meta["packets"] / timing["total"]})
    return {key: median(r[key] for r in runs) for key in runs[0]}


def validation(name, threads=None, no_link=False, no_skip=False, repetitions=3):
    root = RUN / name
    metrics, efficiency = {}, {}
    for domain, inputs in VALIDATION.items():
        rows = {}
        for case, source in inputs.items():
            output = root / domain / case
            if name != "baseline" or not (output / "process_metrics.json").is_file():
                run_worker(source, output, threads, no_link=no_link, no_skip=no_skip)
            rows[case] = score(source, output)
            assert rows[case]["deny_precision"] == rows[case]["deny_recall"] == 1.
            if case == "realistic":
                paths = [output]
                for i in range(1, repetitions):
                    replicate = output.with_name(f"realistic_{i+1}")
                    if name != "baseline" or not (replicate / "process_metrics.json").is_file():
                        run_worker(source, replicate, threads, no_link=no_link, no_skip=no_skip)
                    paths.append(replicate)
                efficiency[domain] = medians(paths)
        metrics[domain] = {"cases": rows, **weighted(rows)}
    result = {"domains": metrics, "combined": combine(metrics), "efficiency": efficiency}
    save(root / "evaluation.json", result)
    print(name, json.dumps({"combined": result["combined"], "efficiency": efficiency}), flush=True)
    return result


def official(source, output, log, *, replay=False):
    args = ([sys.executable, "-B", Path(__file__).resolve(), "official-replay", source, output]
            if replay else [sys.executable, "-B", ST / "generateIOCReport.py", "--input", source,
                            "--policies", POLICY, "--output", output])
    invoke(args, log)
    raw = log.read_text(encoding="utf-8")
    counts = re.findall(r"^(?:valid entries|verdict|category|policy_rule|severity|packet fields)"
                        r"\s+(\d+) of (\d+) correct$", raw, re.M)
    assert len(counts) == 6 and all(a == b for a, b in counts), log
    assert re.search(r"entries listed\s+(\d+) of \1 DROP/DENY packets \(0 extra\)", raw), log
    return int(counts[0][0])


def official_replay(source, output):
    # Validate the completed benchmark artifacts via the unchanged checker,
    # without performing another inference on the final test files.
    import main
    meta = read(output / "run_metadata.json")
    assert Path(meta["input"]).resolve() == source.resolve() and meta["extra_files"] == []

    def use_completed(args):
        assert args == ["--input", str(source), "--policies", str(POLICY), "--output", str(output)]
        return 0

    main.main = use_completed
    script = ST / "generateIOCReport.py"
    sys.argv = [str(script), "--input", str(source), "--policies", str(POLICY), "--output", str(output)]
    runpy.run_path(str(script), run_name="__main__")


def final_benchmark():
    path = RUN / "final_benchmark"
    assert not path.exists(), "Final benchmark may run only once."
    args = [arg for n in CASES for arg in (f"--{n}", TESTS[n])]
    invoke([sys.executable, "-B", ST / "benchmark.py", *args, "--policies", POLICY,
            "--output", path], RUN / "final_benchmark.log")
    rows, checked = {}, {}
    for n in CASES:
        output = path / n
        rows[n] = score(TESTS[n], output)
        checked[n] = official(TESTS[n], output, RUN / f"final_official_{n}.log", replay=True)
    source = FP / "UNSW_NB15_final_project_30k.csv"
    checked["30k"] = official(source, RUN / "official_30k", RUN / "final_official_30k.log")
    save(RUN / "final_evaluation.json", {"cases": rows, **weighted(rows), "official": checked})


def historical():
    """Reconstruct comparable proxy values from archived predictions only."""
    from generateIOCReport import _IMPACT_COVERAGE

    def archived(source, path):
        truth = pd.read_csv(source, usecols=["attack_cat", "verdict"], keep_default_na=False)
        truth["attack_cat"] = truth["attack_cat"].replace({"Backdoors": "Backdoor", "": "Normal"})
        p = pd.read_csv(path / "predictions.csv", keep_default_na=False).sort_values("packet_id")
        assert len(truth) == len(p)
        expected = truth["verdict"]
        action = p["final_action"]
        matching_drop = expected.eq("DROP") & action.eq("DROP")
        exact = p.loc[matching_drop, "attack_cat_pred"].eq(truth.loc[matching_drop, "attack_cat"])
        expanded = sum(actual in _IMPACT_COVERAGE.get(pred, (pred,)) for actual, pred in zip(
            truth.loc[matching_drop, "attack_cat"], p.loc[matching_drop, "attack_cat_pred"], strict=True
        ))
        credit = float((expected.eq("DENY") & action.eq("DENY")).sum()) + .5 * (exact.sum() + expanded)
        union = (expected.ne("PERMIT") | action.ne("PERMIT")).sum()
        return {"accuracy": float(expected.eq(action).mean()), "ioc": float(credit / union) if union else 1.,
                "meta": read(path / "run_metadata.json")["timings_seconds"]}

    runs = FP / "runs"
    history = {}
    for label, archive, inputs in [
        ("step2_test", "bench_baseline", TESTS),
        ("step3_test", "step3/bench_final", TESTS),
        ("step3_5_test", "step3_5/bench_final", TESTS),
        ("step3_course", "step3_5/bench_k30val_old", VALIDATION["course"]),
        ("step3_5_course", "step3_5/bench_k30val", VALIDATION["course"]),
    ]:
        rows = {n: archived(inputs[n], runs / archive / n) for n in CASES}
        history[label] = {"cases": rows, **weighted(rows)}
    save(RUN / "historical.json", history)


def initial_experiments(result):
    path = RUN / "experiments.csv"
    if not path.exists() or len(path.read_text(encoding="utf-8").splitlines()) == 2:
        with path.open("w", encoding="utf-8", newline="") as output:
            csv.writer(output).writerows([
                ["id", "change", "detection", "ioc", "objective", "efficiency", "decision", "reason"],
                [0, "Step 4 baseline", result["combined"]["detection"], result["combined"]["ioc"],
                 sum(result["combined"].values()), json.dumps(result["efficiency"]),
                 "reference", "Unmodified production baseline"],
            ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("worker", "baseline", "validate", "official-replay", "final", "historical"))
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--no-link", action="store_true")
    parser.add_argument("--no-skip", action="store_true")
    args = parser.parse_args()
    if args.mode == "worker":
        worker(*map(Path, args.paths), args.threads, args.no_link, args.no_skip)
    elif args.mode == "official-replay":
        official_replay(*map(Path, args.paths))
    elif args.mode == "baseline":
        initial_experiments(validation("baseline"))
    elif args.mode == "validate":
        validation(args.paths[0], args.threads, args.no_link, args.no_skip)
    elif args.mode == "final":
        final_benchmark()
    elif args.mode == "historical":
        historical()
