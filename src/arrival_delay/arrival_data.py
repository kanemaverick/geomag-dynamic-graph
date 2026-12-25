"""Inputs at the last available observation, never at the future issue time."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import bridge
import shifted
BATCH = Path(__file__).resolve().parents[1]/'jump_escalation'
sys.path.insert(0, str(BATCH))
from fit_batch import COLUMNS, PREV, YEARS, signals, predict_all, predict, save
from clock_data import sample
from policies import annual, prepare, activate, predict as predict_four

SCENARIOS = dict(on_time=(0, 0), station1=(1, 0), chain1=(0, 1),
                 chain2=(0, 2), both=(1, 1))
JUMP = dict(jump10=10, jump16=16, jump26=26)
ALL = dict(wind=25, joint=43, bridge=53)


def compensate(raw, t, s):
    idx = t[:, None]-np.arange(5, -1, -1)
    return bridge.features(raw['delta'][idx-s], raw['mlat'],
                           *(raw[k][idx] for k in ('bz', 'speed', 'pressure', 'dst')))


def make_inputs(qc, extra, clock, work):
    work.mkdir(parents=True, exist_ok=True)
    for path, first, stop in [(qc, 2012, 2025), (extra, 2025, 2026)]:
        raw = signals.segment(path, first, stop)
        if first == 2012:
            early = signals.segment(qc, 2012, 2015)
            delayed = prepare(early, 1)
        for year in range(first, stop):
            for s in (0, 1):
                if s and year < 2015:
                    a = annual(delayed, year, 1)
                    df = sample(early, a, 1)
                    df['year'] = year
                    a = {k: a[k] for k in ('ix', 'dst', 'time', 'events', 'g', 'x')}
                else:
                    df, a = joblib.load(clock/f'data{year}_{s}.joblib')
                start = np.searchsorted(raw['time'], a['time'][0])
                assert np.array_equal(a['dst'], raw['dst'][start:start+len(a['dst'])])
                t = a['ix']+start
                x = np.vstack([compensate(raw, t[i:i+1024], s) for i in range(0, len(t), 1024)])
                assert x.shape == (len(t), 10) and np.isfinite(x).all()
                a['extra'] = x
                joblib.dump((df, a), work/f'input{year}_{s}.joblib')
    print('Annual inputs ready', flush=True)


def frame(work, year, s, d):
    df, a = joblib.load(work/f'input{year}_{s}.joblib')
    n = np.searchsorted(a['ix'], len(a['time'])-d-3)
    for k in ('ix', 'x', 'g', 'extra'):
        a[k] = a[k][:n]
    df = df[df.row < n].copy()
    assert np.array_equal(df.t, a['ix'][df.row])
    jx = np.c_[df[COLUMNS].to_numpy(), a['extra'][df.row]]
    a['gate'] = np.isin(a['ix'], df.t)
    a['issue'] = a['ix']+1+d
    assert a['issue'][-1]+2 < len(a['time'])
    return df, a, np.c_[a['x'], a['extra']], jx


def observed_leads(a, d):
    result = shifted.targets(a['dst'], a['ix'], d)
    # Independent check against the onset calendar including post-onset stale rows.
    label = np.full(len(a['time']), -1, dtype=int)
    for e in a['events']:
        for h in range(3):
            label[e-h] = h
    assert np.array_equal(result, label[a['issue']])
    return result


def estimate(x, lead, weighted):
    y = (lead >= 0).astype(int)
    if np.unique(y).size < 2:
        return float((y.sum()+1)/(len(y)+2))
    w = shifted.weights(lead) if weighted else np.ones(len(y))
    scale = StandardScaler().fit(x)
    lr = LogisticRegression(C=.1, max_iter=500, tol=1e-6)
    return scale, lr.fit(scale.transform(x), y, sample_weight=w/w.mean())


def apply(obj, x):
    if isinstance(obj, float):
        return np.full(len(x), obj)
    scale, model = obj
    return model.predict_proba(scale.transform(x))[:, 1]


def fit(work):
    rows = []
    for case, (s, d) in SCENARIOS.items():
        past = []
        for source in range(2012, 2024):
            df, a, x, jx = frame(work, source, s, d)
            lead = observed_leads(a, d)
            past.append((x, lead, jx, lead[df.row]))
            if source == 2012:
                continue
            year = source+2
            X, y, J, jy = [np.concatenate(part) for part in zip(*past)]
            models = {}
            for k, count in ALL.items():
                if s and k == 'wind':
                    # The 25 upstream inputs and label clock are identical.
                    sibling = 'on_time' if d == 0 else 'chain1'
                    models[k] = joblib.load(work/f'{sibling}_{year}.joblib')[k]
                else:
                    models[k] = estimate(X[:, :count], y, True)
            for k, count in JUMP.items():
                models[k] = estimate(J[:, :count], jy, False)
            rows.append(dict(case=case, year=year, station=s, delay=d, n=len(y),
                             positive=(y >= 0).sum(), timely=(y >= 1).sum(),
                             jump=len(jy), jump_positive=(jy >= 0).sum()))
            joblib.dump(models, work/f'{case}_{year}.joblib')
        print('Trained', case, flush=True)
    save(rows, work/'folds.csv')


if __name__ == '__main__':
    qc, extra, clock, work = map(Path, sys.argv[1:])
    make_inputs(qc, extra, clock, work)
    fit(work)
