"""Train-only principal scores and low-rank driver by station interactions."""
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from common_field import blocks
from experiment import choose, metrics
from pulse import fold_arrays

VIEWS = ('base', 'mask', 'common', 'real', 'perm')


def prepare(row):
    real = row['views']['real_rotate']
    perm = row['views']['perm_rotate']
    views = dict(real=real, perm=perm)
    for name, keep in [('base', 0), ('mask', 3), ('common', 9)]:
        a = real.copy()
        a[:, 25:].reshape(-1, 3, 21)[:, :, keep:] = 0
        views[name] = a
    return {**row, 'views': views}


def scores(train, other):
    x = train.astype(np.float64)
    center = x.mean(axis=0)
    x -= center
    val, vec = np.linalg.eigh(x.T @ x)
    basis = vec[:, -4:][:, ::-1].copy()
    basis[:, val[-4:][::-1] <= max(0., val[-1])*1e-12] = 0
    return x @ basis, (other-center) @ basis


def products(x, z):
    def station(a):
        return a[:, 25:].reshape(-1, 3, 21)[:, :, 3:].reshape(len(a), 54)

    def outer(a, b):
        return (a[:, :, None]*b[:, None, :]).reshape(len(a), 16)

    u, v = scores(x[:, :25], z[:, :25])
    s, t = scores(station(x), station(z))
    p, q = outer(u, s), outer(v, t)
    center = p.mean(axis=0)
    p -= center
    q -= center
    scale = np.sqrt(np.mean(p**2))
    if scale <= 1e-12:
        return np.zeros_like(p), np.zeros_like(q)
    return p/scale, q/scale


def logistic(x, y, w, z):
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(solver='liblinear', C=.1, random_state=42, max_iter=500,
                                   tol=1e-4, intercept_scaling=1.)
        model.fit(x, y, sample_weight=w)
    assert model.n_iter_.max() < 500
    return model.predict_proba(z)[:, 1]


def fit(history, val, test, view, previous):
    x, y, w, z = fold_arrays(history, val, test, view)
    if view == 'base':
        with np.load(previous / f"fold_{test['year']}_base.npz", allow_pickle=False) as cache:
            plain = cache['linear']
    else:
        plain = logistic(x, y, w, z)
    p, q = products(x, z)
    if view in ('base', 'mask'):
        assert not p.any() and not q.any()
        return dict(plain=plain, cross=plain)
    cross = logistic(np.column_stack((x, p)), y, w, np.column_stack((z, q)))
    return dict(plain=plain, cross=cross)


def train(qc, cache, source, out, start, stop):
    out.mkdir(parents=True, exist_ok=True)
    records, data = [], []
    for row in blocks(qc, cache, stop, basis=True):
        test = prepare(row)
        year = test['year']
        if year >= start:
            val = data[-1]
            for view in VIEWS:
                file = out / f'fold_{year}_{view}.npz'
                if not file.exists():
                    pred = fit(data[:-1], val, test, view, source)
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, **pred)
                    tmp.replace(file)
                with np.load(file, allow_pickle=False) as z:
                    for group in ('plain', 'cross'):
                        scores_all = z[group]
                        a, b = np.split(scores_all, [len(val['y'])])
                        assert len(b) == len(test['issue']) and np.isfinite(scores_all).all()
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
    qc, cache, source, out = map(Path, sys.argv[1:5])
    start, stop = map(int, sys.argv[5:7])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    train(qc, cache, source, out, start, stop)
