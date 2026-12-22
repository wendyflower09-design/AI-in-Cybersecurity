"""Sample 26,811 UNSW training rows in the original class proportions."""
import csv
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'model_report'))
import csv_reader
import prompter

SOURCE = ROOT / 'data/splits_v1/train_pool.csv'
OUT = ROOT / 'data/training_18features_unbalanced_v1'
SIZE = 26811
SEED = 42


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    baseline = json.loads((ROOT / 'data/training_v1/training_report.json').read_text())
    assert sha256(ROOT / 'prompter.py') == baseline['prompter_sha256']
    assert sha256(SOURCE) == baseline['source_split_hashes']['train_pool']
    OUT.mkdir(exist_ok=False)

    with SOURCE.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        counts = Counter(row['attack_cat'] for row in reader)
    total = sum(counts.values())
    # Largest remainder allocation keeps the total exact with minimal rounding.
    quotas = {cat: SIZE * n // total for cat, n in counts.items()}
    order = sorted(counts, key=lambda cat: (-(SIZE * counts[cat] % total), cat))
    for cat in order[:SIZE - sum(quotas.values())]:
        quotas[cat] += 1

    rngs = {cat: random.Random(f'{SEED}:{cat}') for cat in counts}
    reservoirs = {cat: [] for cat in counts}
    seen = Counter()
    with SOURCE.open(encoding='utf-8', newline='') as stream:
        for source_row, row in enumerate(csv.DictReader(stream), 1):
            cat = row['attack_cat']
            seen[cat] += 1
            bucket = reservoirs[cat]
            if len(bucket) < quotas[cat]:
                bucket.append((source_row, row))
            else:
                index = rngs[cat].randrange(seen[cat])
                if index < quotas[cat]:
                    bucket[index] = (source_row, row)
    selected = [item for cat in sorted(reservoirs) for item in reservoirs[cat]]
    random.Random(SEED).shuffle(selected)
    assert len(selected) == len({i for i, _ in selected}) == SIZE
    assert Counter(row['attack_cat'] for _, row in selected) == quotas

    with (OUT / 'train_samples.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(row for _, row in selected)
    with (OUT / 'sample_manifest.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['training_row', 'train_pool_data_row', 'attack_cat'])
        writer.writerows((i, source_row, row['attack_cat'])
                         for i, (source_row, row) in enumerate(selected, 1))
    (OUT / 'prompter_snapshot.txt').write_bytes((ROOT / 'prompter.py').read_bytes())
    subprocess.run([sys.executable, str(ROOT / 'build_training_data.py'),
                    '--input', str(OUT / 'train_samples.csv'),
                    '--output', str(OUT / 'train_18features_unbalanced.jsonl')], check=True)

    targets_by_prompt = defaultdict(set)
    with (OUT / 'train_18features_unbalanced.jsonl').open(encoding='utf-8') as stream:
        for sample, line in zip(csv_reader.iter_samples(OUT / 'train_samples.csv'), stream, strict=True):
            messages = json.loads(line)['messages']
            prompt = prompter.build_prompt(sample.fields)
            assert len(prompter.build_body(sample.fields).splitlines()) == 18
            assert messages[0] == {'role': 'user', 'content': prompt}
            assert messages[1]['role'] == 'assistant'
            answer = json.loads(messages[1]['content'])
            assert answer == {'label': sample.truth_label,
                              'type': csv_reader.SCHEMA_TITLE[sample.truth_type]}
            targets_by_prompt[prompt].add(sample.truth_type)

    overlaps = {}
    for split in ('validation', 'test'):
        path = ROOT / f'data/splits_v1/{split}.csv'
        overlaps[split] = sum(prompter.build_prompt(sample.fields) in targets_by_prompt
                              for sample in csv_reader.iter_samples(path))
        assert overlaps[split] == 0

    report = {
        'source': str(SOURCE.relative_to(ROOT)), 'seed': SEED,
        'source_counts': dict(counts), 'source_total': total,
        'allocation': 'Largest remainder rounding of original class proportions',
        'sampling': 'Uniform per-class reservoir sampling without replacement; final seeded shuffle',
        'selected_counts': quotas, 'total_selected': SIZE,
        'normal_fraction': quotas['Normal'] / SIZE,
        'unique_training_prompts': len(targets_by_prompt),
        'mixed_target_prompt_groups': sum(len(v) > 1 for v in targets_by_prompt.values()),
        'held_out_prompt_overlap': overlaps,
        'comparison': 'Original UNSW 26,811-row, 18-feature, 3-epoch model (model_LoRA_3)',
        'notes': [
            'No CIC data or oversampling. No validation/test rows used for training.',
            'Distinct source rows may share a prompt, as in the original baseline.',
            'This compares overall sampling policies, including attack subtype proportions.',
            'Held-out files were read only to check input overlap, not to score or tune a model.'
        ],
        'sha256': {name: sha256(OUT / name) for name in
                   ('train_samples.csv', 'train_18features_unbalanced.jsonl',
                    'sample_manifest.csv', 'prompter_snapshot.txt')},
        'source_sha256': sha256(SOURCE),
    }
    (OUT / 'preparation_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'selected_counts': quotas, 'total': SIZE,
                      'normal_fraction': report['normal_fraction'],
                      'held_out_prompt_overlap': overlaps}, indent=2))


if __name__ == '__main__':
    main()
