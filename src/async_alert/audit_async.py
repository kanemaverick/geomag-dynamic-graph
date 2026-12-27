"""Audit clocks, eligibility and hidden crossings without using fitted scores."""
from pathlib import Path
import sys
import joblib
import numpy as np
from align_data import CASES, frame, save


def verify(work, out):
    rows = []
    for year in range(2012, 2026):
        a = joblib.load(work/f'raw{year}.joblib')
        dst = a['dst']
        q = np.r_[np.zeros(23, bool),
                  np.lib.stride_tricks.sliding_window_view(dst, 24).min(1) > -50]
        events = np.flatnonzero((dst <= -50) & np.r_[False, q[:-1]])
        assert np.array_equal(a['events'], events)
        for case in CASES:
            f = frame(a, case)
            k, d, w, s = (f[key] for key in ('k','d','w','s'))
            common = np.minimum.reduce([k-d,k-w,k-s])
            for age in (d,w,s):
                assert ((age >= 0) & (age <= 3)).all() and (np.diff(k-age) >= 0).all()
            assert np.array_equal(f['ok'], q[k-d])
            assert np.array_equal(f['common'], q[common] & np.r_[True, np.diff(common) > 0])
            assert np.array_equal(f['gate'], a['gate'][np.minimum(k-d,k-s)])
            assert np.array_equal(f['x'][:, 0], dst[k-d])
            assert np.array_equal(f['x'][:, 9:25], a['x'][k-w, 9:25])
            assert np.array_equal(f['x'][:, 25:35], a['x'][k-s, 25:35])
            assert np.array_equal(f['x'][:, 35:39], a['x'][k-w, 35:39])
            assert np.array_equal(f['x'][:, 39:], a['x'][k-s, 39:])
            hidden = np.zeros(len(k), bool)
            label = np.full(len(k), -1)
            for e in events:
                hidden |= (k-d < e) & (k >= e)
                hit = (k < e) & (k+3 >= e)
                label[hit] = e-k[hit]-1
            assert np.array_equal(hidden, f['stale']) and np.array_equal(label, f['y'])
            rows.append(dict(year=year, case=case, hours=len(k), n=len(events),
                             early=((label >= 1) & f['ok']).sum(), hidden=(hidden & f['ok']).sum()))
    save(rows, out/'audits.csv')
    print('Audited', sum(r['hours'] for r in rows), 'decision clocks')


if __name__ == '__main__':
    verify(*map(Path, sys.argv[1:]))
