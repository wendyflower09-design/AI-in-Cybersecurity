"""Audit and sample new CIC DoS records while retaining published features."""
import csv
import hashlib
import json
import random
from collections import Counter, deque
from pathlib import Path

from prepare_cic17_training import rows, fields_and_key, quality_issue, write_csv, DOS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data/target_expansion_v1'
SOURCE = ROOT / 'data/dataset_candidates/mixed_source_v2/CIC17_Pcap_UNSW_features.csv'


def main():
    with SOURCE.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'md5').hexdigest()
    assert digest == '89e1671546d60f785dbbeebc83a4b24f'
    blocked = set()
    for name in ('data/training_18features_cic17_v1/train_samples.csv',
                 'data/splits_v1/validation.csv', 'data/splits_v1/test.csv',
                 'data/target_expansion_v1/Exploits_new_candidates.csv'):
        blocked.update(fields_and_key(row)[1] for _, row in rows(ROOT / name))
    candidates = {}
    excluded = Counter()
    history = deque()
    srv_dst, src_dst = Counter(), Counter()
    for index, row in rows(SOURCE):
        srv, pair = (row['service'], row['dstip']), (row['srcip'], row['dstip'])
        history.append((srv, pair))
        srv_dst[srv] += 1
        src_dst[pair] += 1
        if len(history) > 100:
            old_srv, old_pair = history.popleft()
            srv_dst[old_srv] -= 1
            src_dst[old_pair] -= 1
        if row['category'] not in DOS:
            continue
        issue = quality_issue(row)
        if issue:
            excluded[issue] += 1
            continue
        if int(row['ct_srv_dst']) != srv_dst[srv] or int(row['ct_dst_src_ltm']) != src_dst[pair]:
            excluded['rolling_window_mismatch'] += 1
            continue
        fields, key = fields_and_key(row)
        if key in blocked:
            excluded['existing_or_heldout_input'] += 1
            continue
        if key in candidates:
            excluded['duplicate_input'] += 1
            continue
        candidates[key] = (index, fields | {'attack_cat': 'DoS', 'label': '1'}, row['category'])
    print('Collected CIC DoS candidates', len(candidates), flush=True)
    conflicts = set()
    for _, row in rows(SOURCE):
        if row['category'].startswith('DoS ') and row['label'] == '1':
            continue
        try:
            key = fields_and_key(row)[1]
        except (ValueError, OverflowError):
            continue
        if key in candidates:
            conflicts.add(key)
    records = [value for key, value in candidates.items() if key not in conflicts]
    write_csv(OUT / 'DoS_CIC_new_candidates.csv', (r for _, r, _ in records))
    with (OUT / 'DoS_CIC_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['candidate_row', 'cic_source_row', 'original_category'])
        writer.writerows((i, n, cat) for i, (n, _, cat) in enumerate(records, 1))
    by_type = Counter(cat for _, _, cat in records)
    report = {'source_url': 'https://zenodo.org/records/21879932',
              'source_file': str(SOURCE.relative_to(ROOT)), 'md5': digest,
              'new_eligible_unique_inputs': len(records), 'by_subtype': by_type,
              'excluded_rows': excluded, 'conflicting_inputs': len(conflicts),
              'feature_policy': 'Keep published 18 features; no imputation. Numeric/handshake/directional checks and rolling-100 counters validated.',
              'limitation': 'Publisher-provided UNSW-style extraction; not an independent reproduction of every original UNSW extraction algorithm.'}
    (OUT / 'cic_dos_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
