"""Add audited independent Exploits and DoS samples to reweighted v1."""
import csv
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
from prepare_cic17_training import rows, fields_and_key, write_csv, sha256, DOS

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'model_report'))
import csv_reader
import prompter


def main():
    base = ROOT / 'data/training_18features_reweighted_v1'
    audit = ROOT / 'data/target_expansion_v1'
    out = ROOT / 'data/training_18features_target_expanded_v1'
    assert (ROOT / 'prompter.py').read_bytes() == (base / 'prompter_snapshot.txt').read_bytes()
    report = json.loads((base / 'preparation_report.json').read_text())
    for name, expected in report['sha256'].items():
        assert sha256(base / name) == expected
    out.mkdir(exist_ok=False)

    records = [(row, {'source': 'reweighted_v1', 'source_data_row': n,
                      'source_file': str((base / 'train_samples.csv').relative_to(ROOT))})
               for n, row in rows(base / 'train_samples.csv')]
    original_keys = {fields_and_key(row)[1] for row, _ in records}
    candidates = list(rows(audit / 'Exploits_new_candidates.csv'))
    provenance = {int(row['candidate_row']): int(row['train_pool_data_row'])
                  for _, row in rows(audit / 'Exploits_manifest.csv')}
    additions = [(row, {'source': 'UNSW_new', 'source_data_row': provenance[n],
                        'source_file': 'data/splits_v1/train_pool.csv'})
                 for n, row in random.Random('42:Exploits').sample(candidates, 2997)]

    cic_provenance = {int(row['candidate_row']): row
                      for _, row in rows(audit / 'DoS_CIC_manifest.csv')}
    by_type = defaultdict(list)
    for n, row in rows(audit / 'DoS_CIC_new_candidates.csv'):
        by_type[cic_provenance[n]['original_category']].append((n, row))
    for cat in DOS:
        for n, row in random.Random(f'42:{cat}').sample(by_type[cat], 250):
            additions.append((row, {'source': 'CIC17_new',
                                   'source_file': 'data/dataset_candidates/mixed_source_v2/CIC17_Pcap_UNSW_features.csv',
                                   'source_data_row': int(cic_provenance[n]['cic_source_row']),
                                   'original_category': cat}))
    added_keys = {fields_and_key(row)[1] for row, _ in additions}
    assert len(added_keys) == len(additions) == 3997
    assert not added_keys & original_keys
    combined = records + additions
    random.Random(42).shuffle(combined)
    write_csv(out / 'train_samples.csv', (row for row, _ in combined))
    write_csv(out / 'added_samples.csv', (row for row, _ in additions))
    with (out / 'sample_manifest.jsonl').open('w', encoding='utf-8') as stream:
        for i, (_, provenance_row) in enumerate(combined, 1):
            stream.write(json.dumps({'training_row': i, **provenance_row}) + '\n')
    for name in ('validation.jsonl', 'validation_samples.csv', 'prompter_snapshot.txt'):
        shutil.copyfile(base / name, out / name)
    subprocess.run([sys.executable, str(ROOT / 'build_training_data.py'),
                    '--input', str(out / 'train_samples.csv'),
                    '--output', str(out / 'train_18features_target_expanded.jsonl')], check=True)

    prompt_labels = defaultdict(set)
    with (out / 'train_18features_target_expanded.jsonl').open(encoding='utf-8') as stream:
        for sample, line in zip(csv_reader.iter_samples(out / 'train_samples.csv'), stream, strict=True):
            messages = json.loads(line)['messages']
            prompt = prompter.build_prompt(sample.fields)
            assert messages[0] == {'role': 'user', 'content': prompt}
            assert messages[1]['role'] == 'assistant'
            assert json.loads(messages[1]['content']) == {
                'label': sample.truth_label, 'type': csv_reader.SCHEMA_TITLE[sample.truth_type]}
            prompt_labels[prompt].add(sample.truth_type)
    overlap = {}
    for split in ('validation', 'test'):
        overlap[split] = sum(prompter.build_prompt(sample.fields) in prompt_labels
                             for sample in csv_reader.iter_samples(ROOT / f'data/splits_v1/{split}.csv'))
        assert overlap[split] == 0
    result = {
        'baseline': str(base.relative_to(ROOT)), 'baseline_rows': len(records),
        'rows': len(combined), 'unique_inputs': len(original_keys | added_keys),
        'added_unique_inputs': 3997, 'added_counts': {'Exploits': 2997, 'DoS': 1000, 'Worms': 0},
        'class_counts': dict(Counter(row['attack_cat'] for row, _ in combined)),
        'unique_class_counts': dict(Counter(next(iter(labels)) for labels in prompt_labels.values() if len(labels) == 1)),
        'mixed_target_prompt_groups': sum(len(labels) > 1 for labels in prompt_labels.values()),
        'heldout_prompt_overlap': overlap, 'seed': 42,
        'notes': ['All original baseline training records and repeats retained.',
                  'Each newly added record appears once. Worms unchanged: no newly qualified external data.',
                  'New rows selected without reference to validation/test predictions.',
                  'Validation/test files were read only for feature overlap checks.',
                  'This changes sample composition and training steps at fixed epochs; it is not a controlled single-variable experiment.',
                  'CIC feature compatibility relies on publisher extraction plus documented local consistency checks.'],
        'sha256': {name: sha256(out / name) for name in
                   ('train_samples.csv', 'train_18features_target_expanded.jsonl',
                    'sample_manifest.jsonl', 'validation.jsonl', 'prompter_snapshot.txt')}
    }
    (out / 'preparation_report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
