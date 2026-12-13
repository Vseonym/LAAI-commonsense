import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

PAIRS = [
    ('human', 'gemma', 'Gemma minus Human'),
    ('human', 'ministral', 'Ministral minus Human'),
    ('gemma', 'ministral', 'Ministral minus Gemma'),
]


def summarize(rows, a, b, label):
    ceq_differences = [
        int(r[f'{b}_{condition}_ceq']) - int(r[f'{a}_{condition}_ceq'])
        for r in rows
        for condition in ('baseline', 'augmented')
    ]
    pair_differences = [int(r[f'{b}_pairwise']) - int(r[f'{a}_pairwise']) for r in rows]
    distances = Counter(abs(x) for x in ceq_differences)
    print(f'{label} (n={len(rows)} questions; {len(ceq_differences)} CEQ ratings):')
    print(f'  CEQ mean signed difference: {mean(ceq_differences):+.3f} points')
    print(f'  CEQ mean absolute error:    {mean(abs(x) for x in ceq_differences):.3f} points')
    print(f'  CEQ distance distribution: {", ".join(f"{i}pt={distances[i]}" for i in range(5))}')
    print(f'  Pairwise mean signed diff:  {mean(pair_differences):+.3f} points')
    print(f'  Pairwise mean abs. error:   {mean(abs(x) for x in pair_differences):.3f} points')
    print(f'  Pairwise exact matches:    {sum(x == 0 for x in pair_differences)}/{len(pair_differences)}')
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='results/second_judge_comparison.csv')
    p.add_argument('--output', default='results/second_judge_differences.csv')
    args = p.parse_args()

    with open(args.input, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit('No comparison records were found.')
    required = {'dataset', 'index', 'question_id'}
    for a, b, _ in PAIRS:
        for judge in (a, b):
            required.update((f'{judge}_baseline_ceq', f'{judge}_augmented_ceq', f'{judge}_pairwise'))
    missing = required - set(rows[0])
    if missing:
        raise SystemExit('Missing columns: ' + ', '.join(sorted(missing)))

    extra_names = []
    for a, b, _ in PAIRS:
        prefix = f'{b}_minus_{a}'
        extra_names.extend([f'{prefix}_baseline_ceq', f'{prefix}_augmented_ceq', f'{prefix}_pairwise'])

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + extra_names)
        w.writeheader()
        for row in rows:
            record = dict(row)
            for a, b, _ in PAIRS:
                prefix = f'{b}_minus_{a}'
                for condition in ('baseline', 'augmented'):
                    record[f'{prefix}_{condition}_ceq'] = int(row[f'{b}_{condition}_ceq']) - int(row[f'{a}_{condition}_ceq'])
                record[f'{prefix}_pairwise'] = int(row[f'{b}_pairwise']) - int(row[f'{a}_pairwise'])
            w.writerow(record)

    print(f'Processed {len(rows)} questions. Differences are second judge minus first judge.\n')
    for a, b, label in PAIRS:
        summarize(rows, a, b, label)
    print(f'Saved per-question differences to {path}')


if __name__ == '__main__':
    main()
