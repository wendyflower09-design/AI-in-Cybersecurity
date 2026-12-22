"""Compare the shared parser against the IOC checker on local CSVs."""

import json
import sys
from pathlib import Path

import pandas as pd


FP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FP / "StudentTemplates"))
from helpers import parse_port


def checker_port(value):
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


def differences(values):
    mismatches = []
    for value in values:
        shared = parse_port(value)
        checked = checker_port(value)
        if ("-" if shared is None else shared) != checked:
            mismatches.append({"value": repr(value), "helper": shared, "checker": checked})
    return mismatches


def main():
    data = FP / "data"
    sources = [(data / "raw" / f"UNSW-NB15_{i}.csv", True) for i in range(1, 5)]
    paths = [FP / "UNSW_NB15_final_project_30k.csv"]
    for name in ("testsets", "step3", "step3_5"):
        paths.extend(sorted((data / name).glob("*.csv")))
    sources.extend((path, False) for path in paths)
    results = []
    for path, headerless in sources:
        options = {"header": None, "usecols": [1, 3]} if headerless else {"usecols": ["sport", "dsport"]}
        for mode, read in (("lexical", {"dtype": str, "keep_default_na": False}), ("inferred", {})):
            ports = pd.read_csv(path, encoding="utf-8-sig", low_memory=False, **options, **read)
            unique = {(type(v), repr(v)): v for col in ports for v in ports[col].unique()}
            results.append({"file": path.relative_to(FP).as_posix(), "mode": mode,
                            "unique": len(unique), "differences": differences(unique.values())})
    synthetic = ["0b1011", "0o13", "1_000", "8e1", "80.", "80.0", "0x000b", "-",
                 "0x20205321", "65536", "nan", float("inf"), None]
    report = {"files": len(sources), "per_file": results, "synthetic_differences": differences(synthetic)}
    out = FP / "runs" / "step4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "port_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Checked {len(sources)} files, {sum(r['unique'] for r in results):,} file/mode unique values.")
    print(f"Observed differences: {sum(len(r['differences']) for r in results)}")
    print("Synthetic differences:", report["synthetic_differences"])


if __name__ == "__main__":
    main()
