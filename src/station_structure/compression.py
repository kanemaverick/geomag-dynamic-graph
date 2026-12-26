"""Directional station interactions with a three-hour pressure pulse."""
from pathlib import Path
import sys

import joblib
import numpy as np

from coupling import blocks
from excursion import train_blocks

VIEWS = ('main', 'signed', 'availability', 'attenuated', 'joint')


def pressure_inputs(raw, k):
    assert k.min() >= 2 and k.max() < len(raw)
    x = raw[k[:, None] + np.array([-2, -1, 0])].astype(float)
    valid = (np.isfinite(x) & (x > 0)).all(axis=1)
    logs = np.log2(np.where(valid[:, None], x, 1.))
    j0, j1 = np.tanh(np.diff(logs, axis=1)).T
    pulse = np.maximum(0., np.minimum(j0, -j1))
    return np.column_stack((valid, j0, j1, pulse))


def augment(row, raw, sizes):
    old = row['views']
    base = old['real_main'][:, :47]
    wind = pressure_inputs(raw, row['issue']-1)
    m, p = wind[:, :1], wind[:, 3:4]
    counts = base[:, [29, 35, 41]]*sizes
    np.testing.assert_allclose(counts, counts.round(), atol=1e-5)
    valid = counts.round() >= 2
    t, s = base[:, [34, 40, 46]], base[:, 28:29]
    assert (t[~valid] == 0).all()
    shared = np.column_stack((base, valid, wind, t*p, s*p, t*m, s*m))
    assert shared.shape[1] == 62 and np.isfinite(shared).all()
    views = {}
    for family in ('real', 'perm'):
        z = old[family+'_coupled'][:, 47:]
        zero = np.zeros_like(z)
        pairs = ((zero, zero), (z, zero), (z, z*m), (z*(m-p), zero), (z, z*p))
        for name, pair in zip(VIEWS, pairs, strict=True):
            views[family+'_'+name] = np.column_stack((shared, *pair)).astype('float32')
    np.testing.assert_array_equal(views['real_main'], views['perm_main'])
    return {**row, 'views': views}


def series(qc, cache, stop):
    with np.load(qc, allow_pickle=False) as z:
        lat, stamp, pressure = (z[key] for key in ('mlat', 'time', 'pressure'))
    sizes = np.bincount(np.digitize(abs(lat), [40, 60]), minlength=3)
    assert (sizes > 0).all()
    for row in blocks(qc, cache, stop):
        year = row['year']
        sel = (stamp >= np.datetime64(str(year))) & (stamp < np.datetime64(str(year+1)))
        raw = pressure[sel]
        a = joblib.load(cache / f'raw{year}.joblib')
        np.testing.assert_array_equal(stamp[sel], a['time'])
        ok = np.isfinite(raw)
        np.testing.assert_array_equal(raw[ok], a['wind']['pressure'][ok])
        yield augment(row, raw, sizes)


if __name__ == '__main__':
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:6])
    assert len(sys.argv) == 6 and (start, stop) in ((2015, 2021), (2022, 2024))
    train_blocks(series(qc, cache, stop), out, start, VIEWS, shared=('main',))
