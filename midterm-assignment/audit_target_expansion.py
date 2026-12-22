"""Audit unused Exploits/DoS/Worms inputs in the existing training pool."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from prepare_cic17_training import fields_and_key, rows, write_csv, sha256

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data/target_expansion_v1'
TARGETS = {'Exploits', 'DoS', 'Worms'}


def main():
    OUT.mkdir(exist_ok=False)
    base = ROOT / 'data/training_18features_cic17_v1/train_samples.csv'
    pool = ROOT / 'data/splits_v1/train_pool.csv'
    baseline = json.loads((ROOT / 'data/training_v1/training_report.json').read_text())
    assert sha256(pool) == baseline['source_split_hashes']['train_pool']
    existing = {fields_and_key(row)[1] for _, row in rows(base)}
    candidates = {}
    labels = defaultdict(set)
    raw_counts = Counter()
    for index, row in rows(pool):
        cat = row['attack_cat']
        if cat not in TARGETS:
            continue
        raw_counts[cat] += 1
        fields, key = fields_and_key(row)
        candidates.setdefault(key, (index, fields | {'attack_cat': cat, 'label': row['label']}))
        labels[key].add((cat, row['label']))
    print('Collected target input groups', len(candidates), flush=True)
    # Include other categories when checking contradictory labels for these inputs.
    for _, row in rows(pool):
        if row['attack_cat'] in TARGETS:
            continue
        _, key = fields_and_key(row)
        if key in candidates:
            labels[key].add((row['attack_cat'], row['label']))
    print('Checked cross-category conflicts', flush=True)
    heldout = set()
    for split in ('validation', 'test'):
        path = ROOT / f'data/splits_v1/{split}.csv'
        assert sha256(path) == baseline['source_split_hashes'][split]
        heldout.update(fields_and_key(row)[1] for _, row in rows(path))
    audit = {cat: Counter(raw_pool_rows=raw_counts[cat]) for cat in TARGETS}
    eligible = defaultdict(list)
    for key, (index, row) in candidates.items():
        cat = row['attack_cat']
        audit[cat]['unique_target_inputs'] += 1
        if len(labels[key]) > 1:
            audit[cat]['conflicting_input_groups'] += 1
        elif key in heldout:
            audit[cat]['heldout_overlap'] += 1
        elif key in existing:
            audit[cat]['already_in_baseline'] += 1
        else:
            audit[cat]['new_eligible_inputs'] += 1
            eligible[cat].append((index, row))
    for cat in sorted(TARGETS):
        write_csv(OUT / f'{cat}_new_candidates.csv', (row for _, row in eligible[cat]))
        with (OUT / f'{cat}_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['candidate_row', 'train_pool_data_row'])
            writer.writerows((i, index) for i, (index, _) in enumerate(eligible[cat], 1))
    report = {'source': str(pool.relative_to(ROOT)), 'source_sha256': sha256(pool),
              'baseline': str(base.relative_to(ROOT)), 'classes': audit,
              'policy': 'Deduplicate by normalized 18-feature inputs; reject contradictory labels, existing inputs and held-out overlap.'}
    (OUT / 'local_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
