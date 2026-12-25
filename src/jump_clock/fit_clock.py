"""Fit discrete hazards and lock the decision rule on the preceding year."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import hazard
from clock_data import COLUMNS, PREV, YEARS, backbones, context, freeze

RULES = freeze.RULES
SCORERS = ('prior', 'wind', 'direct', 'full')
STRATEGIES = ('full', 'hold', 'add', 'wind', 'direct', 'short_only')


def classifier(x, y, classes):
    if np.unique(y).size < 2:
        return (np.bincount(y, minlength=classes)+1)/(len(y)+classes)
    return make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000)).fit(x, y)


def proba(model, x, classes):
    if isinstance(model, np.ndarray):
        return np.tile(model, (len(x), 1))
    out = np.zeros((len(x), classes))
    out[:, model.classes_] = model.predict_proba(x)
    return out


def fit(history):
    tr = history[history.target >= 0]
    x = tr[COLUMNS].to_numpy()
    y = tr.target.to_numpy(dtype=int)
    medians = [float(tr.distance[tr.target == k].median()) if (y == k).any() else center
               for k, center in enumerate((2, 5, 15.5), 1)]
    fitted = {'prior': (np.bincount(y, minlength=4)+1)/(len(y)+4),
              'direct': classifier(x, y, 4), 'centers': medians}
    for model, p in [('wind', 10), ('full', 16)]:
        fitted[model] = [classifier(x[ix, :p], label, 2) for ix, label in hazard.risksets(y)]
    return fitted


def predict(df, models):
    x = df[COLUMNS].to_numpy()
    scores = {k: proba(models[k], x, 4) for k in ('prior', 'direct')}
    for k, p in [('wind', 10), ('full', 16)]:
        scores[k] = hazard.compose(np.column_stack([
            proba(m, x[:, :p], 2)[:, 1] for m in models[k]]))
    for value in scores.values():
        np.testing.assert_allclose(value.sum(1), 1., atol=1e-12, rtol=0)
        assert np.isfinite(value).all() and (value >= 0).all()
    return scores


def conditional(p):
    # Re-normalize without looking at whether a crossing actually happened.
    q = p[:, 1:]
    total = q.sum(1, keepdims=True)
    return np.divide(q, total, out=np.full_like(q, 1/3), where=total > 0)


def forecast_hours(p, centers):
    q = conditional(p)
    return np.asarray(centers)[(np.cumsum(q[:, :2], axis=1) < .5).sum(1)]


def probability(s, name):
    return s[name] if name in ('wind', 'direct') else s['full']


def floor(p, near):
    neg = p[near == 0, 1]
    return max(.5, np.nextafter(neg.max(), np.inf)) if len(neg) else 2.


def decide(ref, rows, p, name, threshold, fallback):
    # No outcomes, validation labels or tomorrow's scores are available here.
    s, later = p[:, 1], p[:, 2]+p[:, 3]
    watch = (later > s) & (later >= .20)
    defer = (s < .20) & (watch | (name == 'short_only'))
    urgent = (s >= threshold) & ((s >= later) | (name == 'short_only'))
    mask = ref.copy()
    if not fallback:
        if name != 'add':
            mask[rows[defer]] = False
        if name != 'hold':
            mask[rows[urgent]] = True
    return mask, watch


def lock(df, a, scores, ref, rule, year):
    view = context(a, df)
    ctx = freeze.context(view)
    b, _, _, start, _ = freeze.evaluate(view, ref, rule, ctx, verify=True)
    for name in STRATEGIES:
        p = probability(scores, name)
        cut = floor(p, df.near.to_numpy())
        mask, _ = decide(ref, df.row.to_numpy(), p, name, cut, False)
        c, _, _, fa, _ = freeze.evaluate(view, mask, rule, ctx, verify=True)
        fallback = bool(fa-start or c['hits'] < b['hits'] or c['early'] < b['early']
                        or c['raw_bad'] > b['raw_bad'] or c['raw'] > 104)
        yield dict(year=year, rule=rule, model=name, threshold=cut, fallback=fallback,
                   trial_held=(ref & ~mask).sum(), trial_added=(~ref & mask).sum(),
                   trial_hits=c['hits']-b['hits'], trial_early=c['early']-b['early'],
                   trial_new_false=len(fa-start), **(b if fallback else c))


def train(cache, work):
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    rows = []
    past = [joblib.load(work/'data2012_0.joblib')[0]]
    for year in YEARS:
        past.append(joblib.load(work/f'data{year-2}_0.joblib')[0])
        tr = pd.concat(past, ignore_index=True)
        assert tr.year.max() == year-2
        models = fit(tr)
        joblib.dump(models, work/f'fit{year}.joblib')
        df, a = joblib.load(work/f'data{year-1}_0.joblib')
        scores = predict(df, models)
        for rule in RULES:
            _, ref, _ = backbones(cache, year, a, rule, old)
            rows.extend(lock(df, a, scores, ref, rule, year))
        print(year, len(tr), flush=True)
    with (work/'locked.csv').open('x', newline='') as fp:
        pd.DataFrame(rows).to_csv(fp, index=False, lineterminator='\n')


if __name__ == '__main__':
    train(*map(Path, sys.argv[1:]))
