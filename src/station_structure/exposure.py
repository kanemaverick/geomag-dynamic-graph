"""Separate earlier southward exposure from recent changes at the same clock."""
from pathlib import Path
import sys

import numpy as np

from coupling import blocks
from excursion import train_blocks

VIEWS = ('main', 'signed', 'recent', 'mean', 'prior')
BAND_T = [34, 40, 46]


def exposure(raw, k):
    assert k.min() >= 5 and k.max() < len(raw)
    x = raw[k[:, None] + np.arange(-5, 1)].astype(float)
    valid = np.isfinite(x).all(axis=1)
    u = np.tanh(np.maximum(0., -np.where(valid[:, None], x, 0.))/5.)
    return np.column_stack((valid, u[:, :4].mean(axis=1), u[:, 4:].mean(axis=1),
                            u.mean(axis=1)))


def augment(row, raw):
    old = row['views']
    base = old['real_main'][:, :47]
    v, early, recent, mean = exposure(raw, row['issue']-1).T
    pair = base[:, 26:28].mean(axis=1)
    s = base[:, 28]
    np.testing.assert_allclose(recent, v*pair, atol=1e-7)
    missing = (1-v)[:, None]
    shared = np.column_stack((base, v, early, missing*np.column_stack((pair, s, base[:, BAND_T]))))
    assert shared.shape[1] == 54 and np.isfinite(shared).all()
    factors = (np.zeros_like(v), v*s, recent, mean, early)
    views = {}
    for family in ('real', 'perm'):
        t = old[family+'_main'][:, BAND_T]
        for name, factor in zip(VIEWS, factors, strict=True):
            views[family+'_'+name] = np.column_stack((shared, t*factor[:, None])).astype('float32')
    return {**row, 'views': views}


def series(qc, cache, stop):
    with np.load(qc, allow_pickle=False) as z:
        stamp, bz = z['time'], z['bz']
    for row in blocks(qc, cache, stop):
        year = row['year']
        sel = (stamp >= np.datetime64(str(year))) & (stamp < np.datetime64(str(year+1)))
        yield augment(row, bz[sel])


if __name__ == '__main__':
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:6])
    assert len(sys.argv) == 6 and (start, stop) in ((2015, 2021), (2022, 2024))
    train_blocks(series(qc, cache, stop), out, start, VIEWS, shared=('main',))
