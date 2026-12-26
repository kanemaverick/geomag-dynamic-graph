"""Fit and lock using earlier annual episodes only."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cohort import COLUMNS, PREV, YEARS, activate, freeze, predict, save

B = COLUMNS[:8]
D, L, F = COLUMNS[8:10], COLUMNS[10:13], COLUMNS[13:]
MODELS = dict(core=B, wind=B+D, latitude=B+D+L, decay=B+D+F,
              station=B+L+F, full=B+D+L+F)
MODES = [*MODELS, 'protected']


def fit(frame, follow=False):
    if follow:
        frame = frame[frame.offset >= 0]
    target = frame.offset if follow else frame.distance
    y = (target > 0).to_numpy()
    if np.unique(y).size < 2:
        return float((1+y.sum())/(2+len(y)))
    w = np.ones(len(y)) if follow else np.array([1., 6., 12., 12.])[target]
    scale = StandardScaler().fit(frame[COLUMNS])
    x = pd.DataFrame(scale.transform(frame[COLUMNS]), columns=COLUMNS)
    models = {}
    for name, cols in MODELS.items():
        lr = LogisticRegression(C=.1, max_iter=1000)
        models[name] = lr.fit(x[cols], y, sample_weight=w/w.mean())
    return scale, models


def scores(df, model):
    if isinstance(model, float) or not len(df):
        return {k: np.full(len(df), model if isinstance(model, float) else 0.) for k in MODELS}
    scale, models = model
    x = pd.DataFrame(scale.transform(df[COLUMNS]), columns=COLUMNS)
    return {k: models[k].predict_proba(x[cols])[:, 1] for k, cols in MODELS.items()}


def backbones(cache, year, a, rule, old):
    cut = old[(old.year == year) & (old.rule == rule)].set_index('model')
    b = cut.loc['base', 'threshold']
    u = cut.loc['ungated']
    base = predict(a, joblib.load(cache/f'fit{year}.joblib'))
    ref = activate(a, base, b, 'ungated', u.threshold, u.fallback)
    return base['base'] >= b, ref, base['base'] >= b/2


def context(a, df):
    gate = np.zeros(len(a['ix']), bool)
    gate[df.row] = True
    return dict(a, g=gate)


def extra(name, df, s, half):
    eligible = half[df.row] if name == 'protected' else np.ones(len(df), bool)
    return s['full' if name == 'protected' else name], eligible


def overlay(ref, df, risk, eligible, cut):
    mask = ref.copy()
    mask[df.row] |= eligible & (risk >= cut)
    return mask


def lock_one(df, a, s, ref, half, rule, year):
    view = context(a, df)
    ctx = freeze.context(view)
    b, _, _, start, _ = freeze.evaluate(view, ref, rule, ctx, verify=True)
    for name in MODES:
        risk, eligible = extra(name, df, s, half)
        neg = (df.distance.to_numpy() == 0) & eligible
        cut = np.nextafter(risk[neg].max(), np.inf) if neg.any() else 2.
        mask = overlay(ref, df, risk, eligible, cut)
        c, _, _, fa, _ = freeze.evaluate(view, mask, rule, ctx, verify=True)
        fallback = bool(not neg.any() or fa-start or c['hits'] < b['hits']
                        or c['early'] < b['early'] or c['raw'] > 104)
        yield dict(year=year, rule=rule, model=name, threshold=cut, fallback=fallback,
                   negatives=neg.sum(), **(b if fallback else c))


def train(cache, work):
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    rows = []
    train_parts = []
    for year in YEARS:
        train_parts.append(joblib.load(work/f'input{year-2}_0.joblib')[0])
        if year == 2015:
            train_parts.insert(0, joblib.load(work/'input2012_0.joblib')[0])
        tr = pd.concat(train_parts, ignore_index=True)
        assert tr.year.max() == year-2 and tr.year.min() == 2012
        fitted = fit(tr)
        joblib.dump((fitted, fit(tr, True)), work/f'model{year}.joblib')
        df, a = joblib.load(work/f'input{year-1}_0.joblib')
        s = scores(df, fitted)
        for rule in freeze.RULES:
            _, ref, half = backbones(cache, year, a, rule, old)
            rows.extend(lock_one(df, a, s, ref, half, rule, year))
    with (work/'locked.csv').open('x', newline='') as fp:
        pd.DataFrame(rows).to_csv(fp, index=False, lineterminator='\n')


if __name__ == '__main__':
    train(*map(Path, sys.argv[1:]))
