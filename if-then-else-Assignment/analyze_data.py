import csv

features = [
    'dur', 'spkts', 'dpkts', 'sbytes', 'dbytes',
    'rate', 'sttl', 'dttl', 'sload', 'dload',
    'sloss', 'dloss', 'sinpkt', 'dinpkt',
    'sjit', 'djit', 'swin', 'dwin',
    'smean', 'dmean', 'trans_depth',
    'response_body_len', 'ct_srv_src',
    'ct_state_ttl', 'ct_dst_ltm',
    'ct_src_dport_ltm', 'ct_dst_sport_ltm',
    'ct_dst_src_ltm', 'ct_src_ltm', 'ct_srv_dst'
]

normal = {feature: [] for feature in features}
attack = {feature: [] for feature in features}

with open('UNSW_NB15_balanced_30k.csv',
          newline='',
          encoding='utf-8-sig') as file:
    reader = csv.DictReader(file)

    for row in reader:
        target = attack if row['label'] == '1' else normal

        for feature in features:
            target[feature].append(float(row[feature]))

print(
    f"{'Feature':<22}"
    f"{'Normal median':>16}"
    f"{'Attack median':>16}"
)

for feature in features:
    normal_values = sorted(normal[feature])
    attack_values = sorted(attack[feature])

    normal_median = normal_values[len(normal_values) // 2]
    attack_median = attack_values[len(attack_values) // 2]

    print(
        f"{feature:<22}"
        f"{normal_median:>16.2f}"
        f"{attack_median:>16.2f}"
    )