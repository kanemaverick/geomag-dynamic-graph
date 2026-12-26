"""Discrete conditional risks on the same information set at issue time."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from experiment import choose, metrics
from innovation import series
from low_rank import logistic
from pulse import fold_arrays

INPUTS = dict(base='real_base', mask='real_mask', raw='real_raw',
              perm='perm_state', state='real_state')
HEADS = ('h0', 'h1', 'h2', 'h3', 'h23')


def targets(block):
    issue = block['issue']
    times = issue[:, None] - 1 + np.arange(4)
    mark = np.isin(times, block['events'])
    assert (mark.sum(axis=1) <= 1).all()
    t = np.where(mark.any(axis=1), mark.argmax(axis=1), 4)
    np.testing.assert_array_equal(np.where((t >= 1) & (t <= 3), t-1, -1), block['y'])
    return t


def risk_sets(t):
    for j in range(4):
        yield t >= j, t == j
    yield t >= 2, (t == 2) | (t == 3)


def combine(h0, h1, h2, h3, h23):
    survival = (1-h0) * (1-h1)
    return dict(pool=survival * h23, split=survival * (h2 + (1-h2)*h3))


def fit(history, val, test, view):
    # Only use the common train-only scaling, not the binary labels or weights.
    x, _, _, z = fold_arrays(history, val, test, INPUTS[view])
    t = np.concatenate([targets(block) for block in history])
    heads = {}
    for key, (keep, event) in zip(HEADS, risk_sets(t), strict=True):
        y = event[keep].astype('float32')
        assert 0 < y.sum() < len(y)
        heads[key] = logistic(x[keep], y, np.ones_like(y), z)
    return {**heads, **combine(**heads)}


def train(qc, cache, out, start, stop, *, fitter=fit, scorer=combine, heads=HEADS):
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    out.mkdir(parents=True, exist_ok=True)
    records, data = [], []
    for test in series(qc, cache, stop):
        year = test['year']
        if year >= start:
            val = data[-1]
            for view in INPUTS:
                file = out / f'fold_{year}_{view}.npz'
                if not file.exists():
                    pred = fitter(data[:-1], val, test, view)
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, **pred)
                    tmp.replace(file)
                with np.load(file, allow_pickle=False) as z:
                    scores = scorer(*(z[key] for key in heads))
                    for group, values in scores.items():
                        np.testing.assert_array_equal(values, z[group])
                        assert np.all((values >= 0) & (values <= 1))
                        a, b = np.split(values, [len(val['y'])])
                        assert len(b) == len(test['issue'])
                        threshold, row_val = choose(val, a)
                        for rule in ('cool3', 'merge24'):
                            records.append(dict(year=year, model=group+'_'+view, rule=rule,
                                                val_false=row_val['false'], val_raw=row_val['raw'],
                                                threshold=threshold, **metrics(test, b >= threshold, rule)))
                print(year, view, len(records)//2, flush=True)
                pd.DataFrame(records).to_csv(out / f'annual_{start}.csv', index=False,
                                             lineterminator='\n')
                tmp = out / 'progress.tmp'
                tmp.write_text(json.dumps(dict(year=year, view=view, done=len(records)//2,
                                               updated=time.time())), encoding='utf-8')
                tmp.replace(out / 'progress.json')
        data.append(test)


if __name__ == '__main__':
    train(*map(Path, sys.argv[1:4]), *map(int, sys.argv[4:6]))
