"""Fit only on years before the validation year. Persist local fold models."""
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from align_data import CASES, frame, save, signals, predict
from gapfill import fill

WIDTH = {'upstream': 25, 'ridge': 43, 'risk': 43, 'direct25': 25, 'direct43': 43}
FILLS = ('hold', 'trend', 'upstream', 'ridge')


def design(f):
    return np.column_stack((f['x'], f['d'], f['w'], f['s']))


def inputs(x, name):
    return np.column_stack([x[:, :WIDTH[name]], x[:, -3:]])


def subset(f):
    ok = f['ok']
    return (design(f)[ok], f['y'][ok], f['stale'][ok].astype(int),
            (f['truth']-f['history'][:, 0])[ok])


def classifier(x, y, weight=None):
    if np.unique(y).size < 2:
        return float((y.sum()+1)/(len(y)+2))
    lr = LogisticRegression(C=.1, solver='liblinear', max_iter=500, random_state=42)
    model = make_pipeline(StandardScaler(), lr)
    if weight is None:
        return model.fit(x, y)
    return model.fit(x, y, logisticregression__sample_weight=weight/weight.mean())


def train(work):
    rows = []
    for case in CASES:
        blocks = []
        for source in range(2012, 2024):
            f = frame(joblib.load(work/f'raw{source}.joblib'), case)
            blocks.append(subset(f))
            if source == 2012:
                continue
            year = source+2
            x, y, stale, change = [np.concatenate(part) for part in zip(*blocks)]
            late = x[:, -3] > 0
            obj = {}
            for name in ('direct25', 'direct43'):
                obj[name] = classifier(inputs(x, name), (y >= 0).astype(int),
                                       np.array([1., 6., 12., 12.])[y+1])
            if late.any():
                for name in ('upstream', 'ridge'):
                    reg = make_pipeline(StandardScaler(), Ridge(alpha=10.))
                    obj[name] = reg.fit(inputs(x[late], name), change[late])
                obj['risk'] = classifier(inputs(x[late], 'risk'), stale[late])
            joblib.dump(obj, work/f'{case}_{year}.joblib')
            rows.append(dict(case=case, year=year, hours=len(x), hits=(y >= 0).sum(),
                             delayed=late.sum(), stale=stale.sum()))
        print('Trained', case, flush=True)
    save(rows, work/'folds.csv')


def probability(model, x):
    if isinstance(model, float):
        return np.full(len(x), model)
    return model.predict_proba(x)[:, 1]


def scores(f, obj, old):
    x = design(f)
    late = f['d'] > 0
    p = {'wait': predict(dict(x=f['wait_x']), old), 'asof': predict(dict(x=f['x']), old)}
    errors = {}
    risk = np.zeros(len(x))
    if late.any():
        risk[late] = probability(obj['risk'], inputs(x[late], 'risk'))
    p['risk'] = risk
    for name in FILLS:
        if not late.any():
            p[name] = p['asof']
            continue
        mode, change = name, None
        if name in ('ridge', 'upstream'):
            mode = 'learned'
            change = obj[name].predict(inputs(x[late], name))
        hist = fill(f['history'][late], f['d'][late], mode, change)
        wind = {key: value[late] for key, value in f['wind'].items()}
        updated = f['x'].copy()
        updated[late, :25] = signals.sw_linear.features(dict(wind, dst=hist))
        errors[name] = (hist[:, 0]-f['truth'][late])[f['ok'][late]]
        p[name] = predict(dict(x=updated), old)
    for name in ('direct25', 'direct43'):
        p[name] = probability(obj[name], inputs(x, name))
    return p, errors


if __name__ == '__main__':
    train(Path(sys.argv[1]))
