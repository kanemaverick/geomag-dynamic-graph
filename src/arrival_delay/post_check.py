"""Descriptive audits after replay. No fitting and no policy changes."""
import sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from arrival_data import BATCH, save
from recovery import compare, self_check

MAIN = ('station1', 'chain1')


def extract(g, name):
    z = g[g.model == name]
    assert z.crossing.is_unique
    return dict(zip(z.crossing, z.lead_h.astype(int)))


def decompose(out):
    self_check()
    current = pd.read_csv(out/'events.csv')
    past = pd.read_csv(BATCH/'tables'/'events.csv')
    for (case, year, rule), g in current.groupby(['case', 'year', 'rule']):
        on = extract(past[(past.year == year) & (past.rule == rule)], 'previous')
        old = extract(g, 'previous')
        for name in ('seventh', 'bridge', 'strict', 'jump26', 'replace'):
            changes = extract(g, name)
            assert changes.keys() <= old.keys()
            yield dict(case=case, year=year, rule=rule, model=name,
                       **compare(on, old, {**old, **changes}))


def sensitivity(w):
    signs = np.array(list(product([-1, 1], repeat=10)))
    cols, tags = [], []
    for case in MAIN:
        for rule in ('cool3', 'merge24'):
            g = w[(w.case == case) & (w.rule == rule) & (w.year < 2025)]
            table = g.pivot(index='year', columns='model', values='early')
            assert table.index.tolist() == list(range(2015, 2025))
            for name in table.drop(columns=['previous', 'seventh']):
                tags.append(dict(case=case, rule=rule, model=name))
                cols.append((table[name]-table.previous).to_numpy())
    assert len(cols) == 44
    flips = signs @ np.array(cols).T
    for i, tag in enumerate(tags):
        delta = sum(cols[i])
        yield dict(**tag, delta=delta, nonzero=np.count_nonzero(cols[i]),
                   one_sided=(flips[:, i] >= delta).mean(),
                   family=(flips.max(1) >= delta).mean())


def run(out):
    w = pd.read_csv(out/'warnings.csv')
    save(list(decompose(out)), out/'recovery.csv')
    save(list(sensitivity(w)), out/'sensitivity.csv')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
