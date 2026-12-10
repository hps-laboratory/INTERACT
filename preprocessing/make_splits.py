"""Splits of the demonstration with OpenNeuro ds006036 -> model/configs/splits/cn_age_groups.json.

The healthy controls are sorted by age; the youngest 12 and the oldest 12 subjects form age groups
A and B. As in the paper (Section II-D2), three randomly selected subjects of each age group are
the test subjects, and nine models are trained with the other nine subjects in a
leave-one-subject-out manner (the left-out subject is not used for model selection).

    python preprocessing/make_splits.py --bids-root data/raw/ds006036 --data-dir data/CN
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

GROUP_SIZE, N_TEST, SEED = 12, 3, 0
OUT = Path(__file__).resolve().parent.parent / 'model' / 'configs' / 'splits' / 'cn_age_groups.json'


def main() -> None:
    p = argparse.ArgumentParser(description='Age-group splits of the healthy controls of ds006036.')
    p.add_argument('--bids-root', default='data/raw/ds006036')
    p.add_argument('--data-dir', default='data/CN', help='preprocessed files; subjects without a file are skipped')
    p.add_argument('--group', default='C')
    args = p.parse_args()

    t = pd.read_csv(Path(args.bids_root) / 'participants.tsv', sep='\t')
    t['participant_id'] = t['participant_id'].astype(str).str.strip()
    t = t[(t['Group'].astype(str).str.strip() == args.group)
          & t['participant_id'].map(lambda s: (Path(args.data_dir) / f'{s}.pt').exists())]
    t = t.sort_values(['Age', 'participant_id'])
    if len(t) < 2 * GROUP_SIZE:
        raise SystemExit(f'{len(t)} subjects found; at least {2 * GROUP_SIZE} are needed')

    rng = random.Random(SEED)
    groups = {}
    for name, rows in (('A', t.iloc[:GROUP_SIZE]), ('B', t.iloc[-GROUP_SIZE:])):
        members = rows['participant_id'].tolist()
        test = sorted(rng.sample(members, N_TEST))
        pool = [s for s in members if s not in test]
        groups[name] = {
            'age_range': [int(rows['Age'].min()), int(rows['Age'].max())],
            'members': members, 'test': test,
            'folds': [{'train': [s for s in pool if s != val], 'val': [val]} for val in pool],
        }
    OUT.write_text(json.dumps({
        'group': 'CN',
        'description': f'OpenNeuro ds006036, healthy controls. Age groups A and B: the youngest and the oldest '
                       f'{GROUP_SIZE} subjects. {N_TEST} random test subjects (seed {SEED}); LOSO over the other '
                       f'{GROUP_SIZE - N_TEST}.',
        'groups': groups}, indent=1) + '\n', encoding='utf-8')
    for name, g in groups.items():
        print(f'{name}: {g["age_range"][0]}-{g["age_range"][1]} years, test {g["test"]}, {len(g["folds"])} folds')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
