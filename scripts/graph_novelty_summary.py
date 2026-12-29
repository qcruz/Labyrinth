"""Summarize graph_novelty_probe JSON lines from stdin into two CSVs."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata


NAMES = ['V10', 'Surprise', 'Inverse length', 'Link rarity', 'Structural',
         'Proposed blend', 'Short match', 'Activation', 'Uncertainty',
         'Surprise + inverse length', 'Three-way average']


def features(row):
    # Post-hoc combination of the two strongest individual body measures.
    return [*row, (row[1] + row[2]) / 2, sum(row[1:4]) / 3]


def auc(x, y):
    ranks = rankdata(np.concatenate([x, y]), axis=0)
    return (ranks[:len(x)].sum(0) - len(x)*(len(x)+1)/2) / (len(x)*len(y))


def separation(frozen):
    old = [i for i in frozen if i < 358]
    def values(ids, k=4):
        return np.array([features(frozen[i][k]) for i in ids])

    for start, label in [(358, 'original'), (375, 'refreshed')]:
        new = list(range(start, start+357))
        x, y = values(new), values(old)
        gen = np.random.default_rng(42)
        bs = np.array([auc(x[gen.integers(len(x), size=len(x))],
                           y[gen.integers(len(y), size=len(y))]) for _ in range(1000)])
        diff = bs - bs[:, [0]]
        tab = np.stack([x.mean(0), y.mean(0), auc(x, y),
                        *np.quantile(bs, [.025, .975], axis=0),
                        auc(values(new, 5), values(old, 5)),
                        auc(values(new, 6), values(old, 6)),
                        *np.quantile(diff, [.025, .975], axis=0)], 1)
        for name, row in zip(NAMES, tab):
            yield [label, name, *row.round(6)]


def replay(reps):
    for group in ['new', 'review', 'all']:
        ids = sorted(i for i in reps[1] if group == 'all' or (i >= 375) == (group == 'new'))
        a = np.array([[reps[p][i] for i in ids] for p in (1, 2, 3)])
        delta = a[2] - a[0]
        gen = np.random.default_rng(121)
        boot = delta[gen.integers(len(ids), size=(2000, len(ids)))].mean(axis=1)
        tab = np.stack([*a.mean(axis=1), delta.mean(0),
                        *np.quantile(boot, [.025, .975], axis=0), (delta < 0).mean(0)], 1)
        for name, row in zip(NAMES, tab):
            yield [group, name, *row.round(6)]


def save(name, headers, data):
    path = Path('docs/reviews') / f'novelty-20985-{name}.csv'
    with path.open('w', newline='') as h:
        writer = csv.writer(h, lineterminator='\n')
        writer.writerow(headers.split())
        writer.writerows(data)


def main():
    frozen = {}
    reps = {1: {}, 2: {}, 3: {}}
    for line in sys.stdin:
        row = json.loads(line)
        if row[0] == 'frozen':
            frozen[row[1]] = row
        elif row[0] == 'replay':
            reps[row[2]][row[1]] = features(row[4])
    if len(frozen) != 731 or len(reps[1]) != 64 or not reps[1].keys() == reps[2].keys() == reps[3].keys():
        raise ValueError('Incomplete frozen or repeated-exposure sample')
    save('separation', 'sample formula new_mean review_mean auc low95 high95 first16_auc '
         'with_instruction_auc vs_v10_low95 vs_v10_high95', separation(frozen))
    save('replay', 'sample formula pass1 pass2 pass3 delta low95 high95 fraction_lower', replay(reps))


if __name__ == '__main__':
    main()
