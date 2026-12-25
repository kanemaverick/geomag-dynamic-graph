"""Paired, post-freeze diagnostics for the wind-increase policies in batches 2 to 4."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from audit_first import paired
from relay import annual, mask, evaluate, FIELDS, save

TABLES = Path(__file__).parent / 'tables'


def audit(paths, out):
    names = ('b0002', 'b0003', 'b0004')
    params, expected = {}, {}
    for name in names:
        folder = TABLES / name
        params[name] = json.loads((folder / 'frozen.json').read_text())['best']['params']
        expected[name] = pd.read_csv(folder / 'warnings.csv').set_index(['year', 'rule', 'model'])
    records = {name: [] for name in names}
    changes = {name: [] for name in names}
    for fold, inputs, _ in annual(paths, range(2015, 2026), ('cool3', 'merge24')):
        a, j, p, b, q, r, m, h, ok, v, gate, k, _ = inputs
        protect = a & (v >= .98) & (r < .10)
        wind = fold.f['wind']
        e = wind['speed'][:, :3] * np.maximum(0, -wind['bz'][:, :3]) / 1000
        delta = (e[:, 0] - (e[:, 1] + e[:, 2]) / 2) * 10
        for name, row in params.items():
            assert row[:6] == [1, 2, 101, 0, 2, 1] and row[8] == 0
            add = (~(a | j | p | b) & (v >= row[6] / 1000) & (r < row[7] / 100)
                   & (m + row[9] * h / 100 > -50) & (q >= 0))
            wind_add = add & (delta >= row[10])
            variants = dict(asof=a, previous=j, K=k, protect=k | protect, add=k | wind_add,
                            proposal=k | protect | wind_add, no_wind_filter=k | protect | add)
            assert np.array_equal(ok & variants['proposal'], mask(inputs, row))
            results = {label: evaluate(fold, 'proposal', ok & active)
                       for label, active in variants.items()}
            for label, (c, _, fa) in results.items():
                if label in ('asof', 'previous', 'proposal'):
                    check = expected[name].loc[fold.year, fold.rule, label]
                    assert all(check[key] == c[key] for key in FIELDS)
                records[name].append(dict(year=fold.year, rule=fold.rule, model=label,
                                          **{x: c[x] for x in ('n', 'raw', 'blocked', 'two', *FIELDS)},
                                          new_false_k=len(fa - results['K'][2]),
                                          gone_false_k=len(results['K'][2] - fa)))
            for event in fold.f['events']:
                times = {key: results[key][1].get(event, -1)
                         for key in ('K', 'protect', 'add', 'proposal')}
                if len(set(times.values())) > 1:
                    changes[name].append(dict(year=fold.year, rule=fold.rule,
                                              crossing=str(fold.f['time'][event].astype('datetime64[h]')),
                                              **times))
    for name in names:
        folder = out / name
        folder.mkdir(exist_ok=True, parents=True)
        save(records[name], folder / 'ablation.csv')
        save(changes[name], folder / 'ablation_events.csv')
        save(list(paired(pd.DataFrame(records[name]))), folder / 'paired.csv')


if __name__ == '__main__':
    cache, source, work, dest = map(Path, sys.argv[1:])
    audit((cache, source, work), dest)
