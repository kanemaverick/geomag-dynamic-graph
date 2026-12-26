"""Train an hourly window classifier with additional within-event preferences."""
from functools import partial
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from hazards import INPUTS, train
from pulse import fold_arrays
from stages import clock


def pairs(blocks):
    early, zero, weight = [], [], []
    offset = 0
    for b in blocks:
        pos = {t: offset+i for i, t in enumerate(b['issue'])}
        assert len(pos) == len(b['issue'])
        for e in b['events']:
            if e not in pos:
                continue
            candidates = [pos[e-j] for j in (1, 2) if e-j in pos]
            for i in candidates:
                early.append(i)
                zero.append(pos[e])
                weight.append(1/len(candidates))
        offset += len(pos)
    return np.asarray(early, int), np.asarray(zero, int), np.asarray(weight, float)


def design(x, y, indices):
    early, zero, weights = indices
    assert np.all(y[early] == 1) and np.all(y[zero] == 1)
    ordinary = np.column_stack((x, np.ones(len(x))))
    difference = ordinary[early] - ordinary[zero]
    return (np.vstack((ordinary, difference)), np.r_[y, np.ones(len(early))],
            np.r_[np.ones(len(y)), weights])


def predict(x, y, z, indices):
    rows, labels, weights = design(x, y, indices)
    model = LogisticRegression(solver='liblinear', C=.1, random_state=42, max_iter=500,
                               tol=1e-4, fit_intercept=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(rows, labels, sample_weight=weights)
    assert model.n_iter_.max() < 500
    return model.predict_proba(np.column_stack((z, np.ones(len(z)))))[:, 1]


def fit(history, val, test, view, *, previous):
    x, y, _, z = fold_arrays(history, val, test, INPUTS[view])
    with np.load(previous / f"fold_{test['year']}_{view}.npz", allow_pickle=False) as old:
        baseline = old['window']
        np.testing.assert_array_equal(baseline, old['p'])
        assert len(baseline) == len(z)
    return dict(window=baseline, rank=predict(x, y, z, pairs(history)))


def diagnostic(cache, out, start, stop):
    rows = []
    for year in range(start, stop+1):
        block = clock(cache, year)
        early, zero, _ = pairs([block])
        for view in INPUTS:
            with np.load(out / f'fold_{year}_{view}.npz', allow_pickle=False) as fold:
                for family in ('window', 'rank'):
                    score = fold[family][-len(block['issue']):]
                    diff = score[early] - score[zero]
                    rows.append(dict(year=year, model=family+'_'+view,
                                     events=len(np.unique(zero)), pairs=len(diff),
                                     higher=int((diff > 0).sum()), tied=int((diff == 0).sum())))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:6])
    train(qc, cache, out, start, stop, fitter=partial(fit, previous=Path(sys.argv[6])),
          scorer=lambda rank, window: dict(rank=rank, window=window), heads=('rank', 'window'))
    diagnostic(cache, out, start, stop).to_csv(out / f'pairs_{start}.csv', index=False,
                                               lineterminator='\n')
