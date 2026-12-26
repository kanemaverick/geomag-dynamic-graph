"""Event-level diagnostic and independent reconstruction from the private score cache."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from clock_data import YEARS, save


def check(work, out):
    scores = pd.read_csv(work/'scores.csv', float_precision='round_trip')
    clock = scores[scores.model == 'full'].copy()
    clock['issue'] = pd.to_datetime(clock.jump)+pd.to_timedelta(clock.age+1, unit='h')
    assert clock.issue.is_unique
    estimates = []
    for year in YEARS:
        frame, a = joblib.load(work/f'data{year}_0.joblib')
        days = clock[clock.year == year]
        assert len(frame) == len(days)
        for row, t in zip(days.itertuples(), frame.t):
            assert row.issue == pd.Timestamp(a['time'][t])+pd.Timedelta(hours=1)
            future = a['dst'][t+1:t+25]
            h = next((k for k, v in enumerate(future, 1) if v <= -50), 0)
            assert row.near == (h if h <= 3 else 0)
            if len(future) < 24:
                assert row.target == row.distance == -1
                continue
            assert row.distance == h
            assert row.target == (0 if not h else 1 if h <= 3 else 2 if h <= 6 else 3)
            if h:
                estimates.append((year, t+h))
    main = [item for item in estimates if item[0] < 2025]
    print('Positive update rows and distinct crossings', len(main), len(set(main)))
    chosen = ['2021-04-17T02', '2021-04-17T04', '2024-10-10T16', '2024-10-10T17']
    cases = clock[clock.issue.isin(pd.to_datetime(chosen))].copy()
    cases['issue'] = cases.issue.dt.strftime('%Y-%m-%dT%H')
    assert cases.issue.tolist() == chosen
    save(cases[['jump', 'issue', 'short', 'middle', 'far', 'none', 'distance']], out/'examples.csv')


if __name__ == '__main__':
    check(*map(Path, sys.argv[1:]))
