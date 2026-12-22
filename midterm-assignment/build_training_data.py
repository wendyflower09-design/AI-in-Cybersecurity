"""Convert selected training CSV rows into user/assistant JSONL examples."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model_report"))
import csv_reader
import prompter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "data/training_v1/train_samples.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/training_v1/train.jsonl")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with args.output.open("w", encoding="utf-8", newline="") as output:
        for count, sample in enumerate(csv_reader.iter_samples(args.input), 1):
            target = {
                "label": sample.truth_label,
                "type": csv_reader.SCHEMA_TITLE[sample.truth_type],
            }
            example = {"messages": [
                {"role": "user", "content": prompter.build_prompt(sample.fields)},
                {"role": "assistant",
                 "content": json.dumps(target, separators=(",", ":"))},
            ]}
            output.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Generated {count:,} examples: {args.output}")


if __name__ == "__main__":
    main()
