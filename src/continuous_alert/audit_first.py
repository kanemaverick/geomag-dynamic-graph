"""Descriptive audit of batch 1 after freezing. Never used in the search."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from relay import annual, mask, evaluate, FIELDS, save

BATCH = Path(__file__).parent/'tables'/'b0001'


def paired(table):
    indices = np.random.default_rng(42).integers(0, 10, (5000, 10))
    for rule, g in table[table.year < 2025].groupby('rule'):
        def select(name):
            h = g[g.model == name].set_index('year').sort_index()
            assert list(h.index) == list(range(2015, 2025))
            return h
        for model in ('asof', 'previous', 'K'):
            for metric in ('early', 'hits', 'false'):
                v = (select('proposal')[metric] - select(model)[metric]).to_numpy()
                lo, hi = np.percentile(v[indices].sum(axis=1), [2.5, 97.5])
                yield dict(rule=rule, reference=model, metric=metric, total=v.sum(),
                           lo=lo, hi=hi, min_leave=v.sum()-v.max(), max_leave=v.sum()-v.min(),
                           positive=int((v>0).sum()), negative=int((v<0).sum()), ex2024=v[:-1].sum())


def audit_first(paths, out):
    out.mkdir(exist_ok=True, parents=True)
    frozen = json.loads((BATCH/'frozen.json').read_text())
    row = frozen['best']['params']
    assert row == [2, 2, 101, 0, 2, 5, 840, 24, 0, 0, 40]
    expected = pd.read_csv(BATCH/'warnings.csv').set_index(['year', 'rule', 'model'])
    records, changes = [], []
    for fold, inputs, refs in annual(paths, range(2015, 2026), ('cool3', 'merge24')):
        a, j, p, b, q, r, m, h, ok, v, gate, k, evidence = inputs
        protect = a & (v >= .98) & (r < .10)
        add = gate & (v >= .84) & (r < .24) & (m > -50)
        drop = fold.f['x'][:, 41] >= 40
        variants = dict(asof=a, previous=j, K=k, protect=k|protect, add=k|(add&drop),
                        proposal=k|protect|(add&drop), no_drop_filter=k|protect|add)
        assert np.array_equal(ok & variants['proposal'], mask(inputs, row))
        results = {label:evaluate(fold, 'proposal', ok & active)
                   for label, active in variants.items()}
        for name, (c, lead, fa) in results.items():
            if name in ('asof','previous','proposal'):
                check = expected.loc[fold.year,fold.rule,name]
                assert all(check[key] == c[key] for key in FIELDS)
            records.append(dict(year=fold.year, rule=fold.rule, model=name,
                                **{x:c[x] for x in ('n','raw','blocked','two',*FIELDS)},
                                new_false_k=len(fa-results['K'][2]),
                                gone_false_k=len(results['K'][2]-fa)))
        for e in fold.f['events']:
            times = {key:results[key][1].get(e, -1) for key in ('K','protect','add','proposal')}
            if len(set(times.values()))>1:
                changes.append(dict(year=fold.year, rule=fold.rule,
                                    crossing=str(fold.f['time'][e].astype('datetime64[h]')), **times))
    save(records, out/'ablation.csv')
    save(changes, out/'ablation_events.csv')
    save(list(paired(pd.DataFrame(records))), out/'paired.csv')


if __name__ == '__main__':
    cache, source, work, dest = map(Path, sys.argv[1:])
    audit_first((cache, source, work), dest)
