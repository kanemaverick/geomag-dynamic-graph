"""Expand round-five jump episodes to 24 issue bins, without crossing years."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import horizon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'jump_evolution'))
from cohort import COLUMNS, PREV, YEARS, decay, latitude, ramp, signals, freeze, save
from fit_evolution import backbones, context
from policies import detect

PRIOR = Path(__file__).resolve().parents[1]/'jump_evolution'/'tables'


def features(raw, j, t, lag, x, amplitude):
    age = t-j-lag
    assert np.all((age >= 0) & (age < 24))
    idx = t[:, None]-np.arange(23+lag, -1, -1)
    wind = ramp.features(raw['bz'][idx], raw['speed'][idx], t-j)
    rates = np.zeros((len(t), 6))
    live = age > 0
    block = raw['delta'][(t[live]-lag)[:, None]-np.arange(23, -1, -1)]
    if live.any():
        rates[live] = np.column_stack([fn(block, raw['mlat'], age[live])
                                       for fn in (latitude.features, decay.features)])
    values = np.c_[amplitude, age, x[:, [0, 4, 6]], wind[:, 0],
                   x[:, 36], x[:, 22], wind[:, 1:], rates]
    assert values.shape == (len(t), len(COLUMNS)) and np.isfinite(values).all()
    return pd.DataFrame(values, columns=COLUMNS)


def sample(raw, a, lag):
    start = np.searchsorted(raw['time'], a['time'][0])
    sl = slice(start, start+len(a['time']))
    assert np.array_equal(a['dst'], raw['dst'][sl])
    jumps = detect(a['ix'], raw['delta'][sl][:, abs(raw['mlat']) <= 55])
    mark = np.zeros(len(a['time']), int)
    for j in jumps:
        mark[j+lag:j+lag+24] = j
    ids = np.flatnonzero(mark[a['ix']])
    t = a['ix'][ids]
    j = mark[t]
    df = features(raw, j+start, t+start, lag, a['x'][ids], np.array([jumps[k] for k in j]))
    df['row'], df['j'], df['t'] = ids, j, t
    df['jump'] = a['time'][j].astype('datetime64[h]').astype(str)
    d = horizon.labels(a['dst'], t)
    # Independent calendar check, including the last 21 issuable bins of the year.
    audit = np.array([min((e-k for e in a['events'] if k < e <= k+24), default=0)
                      for k in t], dtype=int)
    complete = t+24 < len(a['dst'])
    assert np.array_equal(d, np.where(complete, audit, -1))
    df['distance'], df['target'] = d, horizon.bins(d)
    df['near'] = np.where(audit <= 3, audit, 0)
    return df


def build(qc, extra, prior, work):
    work.mkdir(parents=True, exist_ok=True)
    for path, first, stop in [(qc, 2012, 2025), (extra, 2025, 2026)]:
        raw = signals.segment(path, first, stop)
        for year in range(first, stop):
            for lag in ([0] if year < 2015 else [0, 1]):
                old, a = joblib.load(prior/f'input{year}_{lag}.joblib')
                df = sample(raw, a, lag)
                overlap = df[df.age.between(1, 4)]
                assert np.array_equal(overlap.row, old.row)
                np.testing.assert_allclose(overlap[COLUMNS], old[COLUMNS], rtol=0, atol=1e-10)
                assert np.array_equal(overlap.near, old.distance)
                df['year'] = year
                joblib.dump((df, a), work/f'data{year}_{lag}.joblib')
    print('All annual label and overlapping feature checks passed.')


if __name__ == '__main__':
    build(*map(Path, sys.argv[1:]))
