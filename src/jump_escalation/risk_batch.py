"""Evaluate the frozen score families with year-paired uncertainty."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from fit_batch import bands, save
from diagnostics import weighted_ap

LABELS = ['none', 'short', 'middle', 'far']


def evaluate(rows):
    y = rows.target.to_numpy(int)
    p = rows[LABELS].to_numpy()
    c = dict(n=len(y), any_event=(y > 0).sum(), rps=bands.rps(p, y).mean(),
             brier=((np.eye(4)[y]-p)**2).sum()/len(y))
    pred = p[:, 1:].argmax(1)+1
    for k, band in enumerate(LABELS[1:], 1):
        hits = y == k
        c[band] = hits.sum()
        c[band+'_ap'] = average_precision_score(hits, p[:, k]) if 0 < hits.sum() < len(y) else None
        c[band+'_right'] = (pred[hits] == k).sum()
    c.update(mid_brier=((p[:, 2]-(y == 2))**2).mean(),
             mid_to_short=(pred[y == 2] == 1).sum(), mid_to_far=(pred[y == 2] == 3).sum())
    return c


def pair(df):
    mult = np.random.default_rng(42).multinomial(10, [.1]*10, 5000)
    w = np.vstack([np.ones(10), mult])
    metrics = {}
    for model in ['pool', 'old', 'upstream']:
        rows = df[df.model == model]
        ix = rows.year.to_numpy()-2015
        y = rows.target.to_numpy(int)
        p = rows[LABELS].to_numpy()
        def agg(value):
            return (w @ np.bincount(ix, value, minlength=10))/(w @ np.bincount(ix, minlength=10))
        aps = [weighted_ap(y == 2, p[:, 2], w[i:i+80, ix]) for i in range(0, len(w), 80)]
        metrics[model] = dict(mid_ap=np.concatenate(aps),
                              mid_brier=agg((p[:, 2]-(y == 2))**2), rps=agg(bands.rps(p, y)))
    for ref in ['old', 'upstream']:
        for metric, score in metrics['pool'].items():
            delta = score-metrics[ref][metric]
            assert np.isfinite(delta).all()
            lo, hi = np.percentile(delta[1:], [2.5, 97.5])
            yield dict(reference=ref, metric=metric, difference=delta[0], lower=lo, upper=hi)


def run(work, out):
    raw = pd.read_csv(work/'scores.csv', float_precision='round_trip')
    all_rows = raw[raw.target >= 0]
    main = all_rows[all_rows.year < 2025]
    scores, bins, confusion = [], [], []
    for scope, part in [('2015-24', main), *all_rows.groupby('year')]:
        for model, rows in part.groupby('model'):
            for stage, group in [('all', rows), ('jump', rows[rows.age == 0])]:
                tags = dict(scope=scope, model=model, stage=stage)
                scores.append(dict(**tags, **evaluate(group)))
                if scope != '2015-24':
                    continue
                y = group.target.to_numpy(int)
                p = group[LABELS].to_numpy()
                for lo, (n, avg, obs) in zip([0, .05, .1, .2, .5], bands.calibration(p, y)):
                    if n:
                        bins.append(dict(**tags, lower=lo, n=int(n), predicted=avg, rate=obs))
                pred = p[:, 1:].argmax(1)+1
                for k, label in enumerate(LABELS[1:], 1):
                    counts = np.bincount(pred[y == k], minlength=4)
                    confusion.append(dict(**tags, actual=label, short=counts[1],
                                          middle=counts[2], far=counts[3]))
    save(scores, out/'risk.csv')
    save(bins, out/'calibration.csv')
    save(confusion, out/'confusion.csv')
    save(list(pair(main)), out/'risk_pairs.csv')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
