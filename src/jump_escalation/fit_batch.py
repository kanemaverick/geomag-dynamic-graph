"""Annual training and validation scores for the batched decision study."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import precursors
import bands
CLOCK = Path(__file__).resolve().parents[1]/'jump_clock'
sys.path.insert(0, str(CLOCK))
from clock_data import COLUMNS, PREV, YEARS, backbones, signals, freeze, save
from fit_clock import predict, classifier, proba, hazard

GROUPS = ('dst', 'drive', 'pressure', 'decline', 'zones')
SLICES = {k: list(range(16))+[16+2*i, 17+2*i] for i, k in enumerate(GROUPS)}
SLICES.update(upstream=list(range(22)), expanded=list(range(26)))


def prepare(qc, extra, clock, work):
    work.mkdir(parents=True, exist_ok=True)
    for path, first, stop in [(qc, 2012, 2025), (extra, 2025, 2026)]:
        raw = signals.segment(path, first, stop)
        for year in range(first, stop):
            for lag in ([0, 1] if year >= 2015 else [0]):
                df, a = joblib.load(clock/f'data{year}_{lag}.joblib')
                start = np.searchsorted(raw['time'], a['time'][0])
                assert np.array_equal(a['dst'], raw['dst'][start:start+len(a['dst'])])
                ix = df.t.to_numpy()[:, None]+start-np.arange(5, -1, -1)
                new = precursors.features(*(raw[k][ix] for k in ('dst', 'bz', 'speed', 'pressure')),
                                          raw['delta'][ix-lag], raw['mlat'])
                assert new.shape == (len(df), 10) and np.isfinite(new).all()
                np.save(work/f'new{year}_{lag}.npy', new)


def data(clock, work, year, lag=0):
    df, a = joblib.load(clock/f'data{year}_{lag}.joblib')
    extra = np.load(work/f'new{year}_{lag}.npy')
    return df, a, np.c_[df[COLUMNS].to_numpy(), extra]


def train(x, y):
    valid = y >= 0
    x, y = x[valid], y[valid]
    models = {k: [classifier(x[ix][:, cols], z, 2) for ix, z in hazard.risksets(y)]
              for k, cols in SLICES.items()}
    models['direct26'] = classifier(x, y, 4)
    models['mid'] = classifier(x, (y == 2).astype(int), 2)
    return models


def logit(q):
    p = np.clip(q, 1e-6, 1-1e-6)
    return np.log(p/(1-p)).reshape(-1, 1)


def predict_all(models, x, old):
    p = {'old': old['full'], 'wind': old['wind'], 'direct16': old['direct']}
    for k, cols in SLICES.items():
        h = np.column_stack([proba(m, x[:, cols], 2)[:, 1] for m in models[k]])
        p[k] = hazard.compose(h)
    p['direct26'] = proba(models['direct26'], x, 4)
    q = proba(models['mid'], x, 2)[:, 1]
    p['tilt'] = bands.tilt(p['expanded'], q)
    p['pool'] = bands.blend(p['tilt'], p['direct26'])
    calibrator = models.get('calibrator')
    if calibrator is not None:
        adjust = calibrator.predict_proba(logit(p['pool'][:, 2]))[:, 1]
        p['calibrated'] = bands.tilt(p['pool'], adjust)
    else:
        p['calibrated'] = p['pool']
    for v in p.values():
        np.testing.assert_allclose(v.sum(1), 1., atol=1e-12, rtol=0)
        assert np.isfinite(v).all() and (v >= 0).all()
    return p


def fit_years(clock, work):
    xs, ys, rows = [], [], []
    for year in range(2012, 2024):
        df, _, x = data(clock, work, year)
        xs.append(x)
        ys.append(df.target.to_numpy(int))
        if year < 2013:
            continue
        target = year+2
        y = np.concatenate(ys)
        models = train(np.vstack(xs), y)
        val, _, vx = data(clock, work, target-1)
        old = predict(val, joblib.load(clock/f'fit{target}.joblib'))
        p = predict_all(models, vx, old)['pool']
        usable = val.target.to_numpy() >= 0
        mid = (val.target.to_numpy()[usable] == 2).astype(int)
        if min(mid.sum(), len(mid)-mid.sum()) >= 5:
            models['calibrator'] = LogisticRegression(C=1., max_iter=1000).fit(
                logit(p[usable, 2]), mid)
        rows.append(dict(year=target, train=int((y >= 0).sum()), validation=len(mid),
                         positives=mid.sum(), calibrated='calibrator' in models))
        joblib.dump(models, work/f'batch{target}.joblib')
        print('Trained through', year, flush=True)
    save(rows, work/'folds.csv')


if __name__ == '__main__':
    qc, extra, clock, work = map(Path, sys.argv[1:])
    prepare(qc, extra, clock, work)
    fit_years(clock, work)
