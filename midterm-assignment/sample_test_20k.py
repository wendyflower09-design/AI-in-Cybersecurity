"""Create a fixed 20,000-row proportional sample of the held-out test split."""
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'model_report'))
import csv_reader
import prompter


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    source = ROOT / 'data/splits_v1/test.csv'
    output = ROOT / 'data/test_20k_v1'
    size, seed = 20000, 42
    splits = json.loads((ROOT / 'data/splits_v1/split_report.json').read_text())
    assert digest(source) == splits['splits']['test']['sha256']
    assert (ROOT / 'prompter.py').read_bytes() == (ROOT / 'data/training_18features_reweighted_v1/prompter_snapshot.txt').read_bytes()
    output.mkdir(exist_ok=False)
    with source.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        counts = Counter(row['attack_cat'] for row in reader)
    total = sum(counts.values())
    quotas = {cat: size * count // total for cat, count in counts.items()}
    ranked = sorted(counts, key=lambda cat: (-(size * counts[cat] % total), cat))
    for cat in ranked[:size - sum(quotas.values())]:
        quotas[cat] += 1
    buckets = {cat: [] for cat in counts}
    generators = {cat: random.Random(f'{seed}:{cat}') for cat in counts}
    seen = Counter()
    with source.open(encoding='utf-8', newline='') as stream:
        for index, row in enumerate(csv.DictReader(stream), 1):
            cat = row['attack_cat']
            seen[cat] += 1
            if len(buckets[cat]) < quotas[cat]:
                buckets[cat].append((index, row))
            else:
                position = generators[cat].randrange(seen[cat])
                if position < quotas[cat]:
                    buckets[cat][position] = (index, row)
    selected = [item for cat in sorted(buckets) for item in buckets[cat]]
    random.Random(seed).shuffle(selected)
    assert len(selected) == len({index for index, _ in selected}) == size
    assert Counter(row['attack_cat'] for _, row in selected) == quotas

    train_prompts = {json.loads(line)['messages'][0]['content'] for line in
                     (ROOT / 'data/training_18features_reweighted_v1/train_18features_reweighted.jsonl').read_text(encoding='utf-8').splitlines()}
    prompts = [prompter.build_prompt(csv_reader.row_fields(row)) for _, row in selected]
    overlap = sum(prompt in train_prompts for prompt in prompts)
    assert overlap == 0

    with (output / 'test_subset.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(row for _, row in selected)
    with (output / 'sample_manifest.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_row', 'test_source_row', 'attack_cat'])
        writer.writerows((i, index, row['attack_cat']) for i, (index, row) in enumerate(selected, 1))
    # Re-read the serialized CSV using the professor's parser.
    samples = list(csv_reader.iter_samples(output / 'test_subset.csv'))
    assert len(samples) == size
    assert [prompter.build_prompt(sample.fields) for sample in samples] == prompts
    assert all(sample.truth_type in csv_reader.SCHEMA_TITLE for sample in samples)
    report = {
        'source': str(source.relative_to(ROOT)), 'source_rows': total,
        'rows': size, 'seed': seed,
        'method': 'Proportional class quotas using largest remainders; per-class reservoir sampling without replacement',
        'source_counts': dict(counts), 'selected_counts': quotas,
        'unique_prompts': len(set(prompts)), 'selected_model_training_prompt_overlap': overlap,
        'source_sha256': digest(source), 'output_sha256': digest(output / 'test_subset.csv'),
        'prompter_sha256': digest(ROOT / 'prompter.py'),
        'notes': ['No model predictions or correctness were used in sampling.',
                  'Distinct source records may share prompts; source rows are not repeated.',
                  'This is a subset of the existing test split, not a new independent split.',
                  'Rare-class metrics have very small sample support.']
    }
    (output / 'sampling_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
