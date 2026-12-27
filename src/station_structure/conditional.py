"""Separate a three-hour hit from conditional lead time within that window."""
from pathlib import Path
import sys

import numpy as np

from hazards import INPUTS, targets, train
from low_rank import logistic
from pulse import fold_arrays


def tasks(t):
    hit = (t >= 1) & (t <= 3)
    return hit, t[hit] >= 2


def combine(p, q):
    assert p.shape == q.shape and p.ndim == 1
    for v in (p, q):
        assert np.all((v >= 0) & (v <= 1))
    return dict(window=p, product=p*q)


def fit(history, val, test, view):
    # Fit the scaler on all training rows only. Both tasks use unit weights.
    x, _, _, z = fold_arrays(history, val, test, INPUTS[view])
    hit, ahead = tasks(np.concatenate([targets(block) for block in history]))
    assert 0 < hit.sum() < len(hit) and 0 < ahead.sum() < len(ahead)
    p = logistic(x, hit.astype('float32'), np.ones(len(x), dtype='float32'), z)
    q = logistic(x[hit], ahead.astype('float32'), np.ones(len(ahead), dtype='float32'), z)
    return dict(p=p, q=q, **combine(p, q))


if __name__ == '__main__':
    train(*map(Path, sys.argv[1:4]), *map(int, sys.argv[4:6]),
          fitter=fit, scorer=combine, heads=('p', 'q'))
