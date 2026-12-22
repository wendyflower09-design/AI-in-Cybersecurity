import csv

rows = []

with open(
    'UNSW_NB15_balanced_30k.csv',
    newline='',
    encoding='utf-8-sig'
) as file:
    reader = csv.DictReader(file)

    for raw_row in reader:
        row = {}

        for key, value in raw_row.items():
            try:
                row[key] = float(value)
            except (ValueError, TypeError):
                row[key] = value

        rows.append(row)


def baseline(row):
    
    if row['sttl'] > 200 and row['dpkts'] == 0:
        return True

    if row['rate'] > 100000 and row['dur'] < 0.001:
        return True

    if row['sload'] > 10000000 and row['dload'] == 0:
        return True

    if row['ct_state_ttl'] == 2 and row['dpkts'] == 0:
        return True

    return False


def candidate_matches(row, feature, operator, threshold):
    if operator == '<':
        return row[feature] < threshold
    else:
        return row[feature] > threshold


def test_rule(name, candidate_rule):
    tp = fp = tn = fn = 0
    new_tp = new_fp = 0

    for row in rows:
        actual_attack = row['label'] == 1
        baseline_prediction = baseline(row)
        candidate_prediction = candidate_rule(row)

        prediction = baseline_prediction or candidate_prediction

        if candidate_prediction and not baseline_prediction:
            if actual_attack:
                new_tp += 1
            else:
                new_fp += 1

        if prediction and actual_attack:
            tp += 1
        elif prediction and not actual_attack:
            fp += 1
        elif not prediction and actual_attack:
            fn += 1
        else:
            tn += 1

    accuracy = (tp + tn) / len(rows) * 100
    precision = tp / (tp + fp) * 100
    recall = tp / (tp + fn) * 100
    f1 = 2 * precision * recall / (precision + recall)

    print(
        f"{name:<45} "
        f"newTP={new_tp:<5} "
        f"newFP={new_fp:<5} "
        f"accuracy={accuracy:5.1f}% "
        f"precision={precision:5.1f}% "
        f"recall={recall:5.1f}% "
        f"F1={f1:5.1f}%"
    )

tests = [
    (
        "state=1 and sjit>2000",
        lambda row: (
            row['ct_state_ttl'] == 1
            and row['sjit'] > 2000
        )
    ),
    (
        "state=1 and sjit>5000",
        lambda row: (
            row['ct_state_ttl'] == 1
            and row['sjit'] > 5000
        )
    ),
    (
        "state=1 and sjit>1000 and dttl>200",
        lambda row: (
            row['ct_state_ttl'] == 1
            and row['sjit'] > 1000
            and row['dttl'] > 200
        )
    ),
    (
        "state=1 and sjit>1000 and sttl>200",
        lambda row: (
            row['ct_state_ttl'] == 1
            and row['sjit'] > 1000
            and row['sttl'] > 200
        )
    ),
]

for name, rule in tests: 
    test_rule(name, rule)