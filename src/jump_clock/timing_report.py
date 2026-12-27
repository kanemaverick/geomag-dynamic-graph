"""Evaluate probability, ordering and remaining hours without selecting alerts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from clock_data import save
from fit_clock import SCORERS
from diagnostics import weighted_ap

LABELS = ['none', 'short', 'middle', 'far']


def components(rows):
    y = rows.target.to_numpy(int)
    p = rows[LABELS].to_numpy()
    truth = np.eye(4)[y]
    brier = ((truth-p)**2).sum(1)
    loss = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))
    return y, p, brier, loss


def evaluate(rows, tags):
    y, p, brier, loss = components(rows)
    real = rows[rows.target > 0]
    err = real.estimate-real.distance
    summary = dict(**tags, n=len(y), events=len(real), brier=brier.mean(), logloss=loss.mean(),
                   correct_band=(real.band == real.target).mean(), mae=err.abs().mean(),
                   median_ae=err.abs().median(), bias=err.mean())
    ranks = []
    for k, label in enumerate(LABELS):
        binary = y == k
        both = 0 < binary.sum() < len(binary)
        ranks.append(dict(**tags, band=label, n=len(y), positive=binary.sum(),
                          rate=binary.mean(), mean_score=p[:, k].mean(),
                          brier=((binary-p[:, k])**2).mean(),
                          ap=average_precision_score(binary, p[:, k]) if both else None,
                          auc=roc_auc_score(binary, p[:, k]) if both else None))
    return summary, ranks


def distributions(rows, tags):
    for k, label in enumerate(LABELS[1:], 1):
        choices = rows[rows.target == k]
        yield dict(**tags, actual=label, n=len(choices),
                   **{name: (choices.band == v).sum() for v, name in enumerate(LABELS[1:], 1)})


def calibrate(rows, tags):
    for k, name in enumerate(LABELS[1:], 1):
        edges = [0, .05, .1, .2, .5, 1.01]
        for lo, hi in zip(edges, edges[1:]):
            block = rows[(rows[name] >= lo) & (rows[name] < hi)]
            if len(block):
                yield dict(**tags, band=name, lower=lo, n=len(block),
                           mean_score=block[name].mean(), observed=(block.target == k).mean())


def paired_risk(df):
    # Use the same year multiplicities for all models, and retain score ties.
    mult = np.random.default_rng(42).multinomial(10, [.1]*10, 5000)
    weights = np.vstack([np.ones(10), mult])
    metrics = {}
    for model in SCORERS:
        rows = df[df.model == model].sort_values(['year', 'jump', 'age'])
        y, p, brier, loss = components(rows)
        year = rows.year.to_numpy()-2015
        def pooled(value, keep):
            v = np.bincount(year[keep], weights=value[keep], minlength=10)
            n = np.bincount(year[keep], minlength=10)
            return (weights @ v)/(weights @ n)
        vals = dict(brier=pooled(brier, y >= 0), logloss=pooled(loss, y >= 0),
                    mae=pooled(abs(rows.estimate-rows.distance).to_numpy(), y > 0))
        for k, name in enumerate(LABELS[1:], 1):
            parts = []
            for start in range(0, len(weights), 96):
                w = weights[start:start+96, year]
                ok = (w[:, y == k].sum(1) > 0) & (w[:, y != k].sum(1) > 0)
                block = np.full(len(w), np.nan)
                block[ok] = weighted_ap(y == k, p[:, k], w[ok])
                parts.append(block)
            vals[name+'_ap'] = np.concatenate(parts)
        metrics[model] = vals
    for model in SCORERS:
        if model == 'full':
            continue
        for key in metrics[model]:
            delta = metrics['full'][key]-metrics[model][key]
            lo, hi = np.nanpercentile(delta[1:], [2.5, 97.5])
            yield dict(reference=model, metric=key, difference=delta[0], lower=lo, upper=hi,
                       valid=np.isfinite(delta[1:]).sum())


def report(work, out):
    raw = pd.read_csv(work/'scores.csv', float_precision='round_trip')
    raw['stage'] = pd.cut(raw.age, [-1, 0, 4, 8, 23], labels=['jump', '1-4', '5-8', '9-23'])
    summaries, ranks, cal, confusion = [], [], [], []
    main = raw[raw.year < 2025]
    for scope, part in [('2015-24', main), *raw.groupby('year')]:
        for model, all_rows in part.groupby('model'):
            for stage, group in [('all', all_rows), *all_rows.groupby('stage', observed=True)]:
                rows = group[group.target >= 0]
                if not len(rows):
                    continue
                tag = dict(scope=scope, model=model, stage=stage)
                summary, detail = evaluate(rows, tag)
                summaries.append(dict(**summary, censored=len(group)-len(rows)))
                ranks.extend(detail)
                if scope in ('2015-24', 2025):
                    confusion.extend(distributions(rows, tag))
                    if stage == 'all':
                        cal.extend(calibrate(rows, tag))
    save(summaries, out/'timing.csv')
    save(ranks, out/'bands.csv')
    save(cal, out/'calibration.csv')
    save(confusion, out/'confusion.csv')
    save(list(paired_risk(main[main.target >= 0])), out/'risk_deltas.csv')


if __name__ == '__main__':
    report(*map(Path, sys.argv[1:]))
