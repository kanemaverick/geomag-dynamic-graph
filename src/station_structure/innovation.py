"""Bandwise causal filtering of horizontal field increments."""
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np

from geo_inputs import frame, scales, scramble, station_delta
from excursion import train_blocks

VIEWS = ('base', 'mask', 'raw', 'state', 'innovation')
REUSE = {('base', g): ('base', 'plain') for g in ('real', 'perm')}


def update(y, q):
    """Filter one calendar year on its full hourly clock, including unavailable rows."""
    state = np.zeros(y.shape, dtype=float)
    error = np.zeros_like(state)
    last = np.zeros(y.shape[1])
    for t, row in enumerate(y):
        pred = .8 * last
        error[t] = np.where(np.isfinite(row), row - pred, 0.)
        state[t] = last = pred + .5 * q[t] * error[t]
    return state, error


def signals(delta, lat):
    band = np.digitize(abs(lat), [40, 60])
    y = np.full((len(delta), 3), np.nan)
    q = np.zeros_like(y)
    for i in range(3):
        data = delta[:, band == i]
        assert data.shape[1] > 0
        ok = np.isfinite(data)
        q[:, i] = ok.mean(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            median = np.nanmedian(np.where(ok, data, np.nan), axis=1)
        y[:, i] = np.where(ok.sum(axis=1) >= 2, median, np.nan)
    state, error = update(y, q)
    return np.column_stack((q, np.isfinite(y))), dict(
        raw=np.nan_to_num(y), state=state, innovation=error)


def pack(a, delta, lat, year, order=VIEWS, transform=None):
    f = frame(a, 'dst1')
    k = f['k'][f['ok']]
    assert np.all(f['d'] == 1) and np.all(f['s'] == 0) and np.all(f['w'] == 0)
    np.testing.assert_array_equal(f['history'][:, 0], a['dst'][f['k']-1])
    base = f['x'][f['ok'], :25]
    views = {}
    for family, values in [('real', delta), ('perm', scramble(delta, 42+year))]:
        mask, channels = signals(values, lat)
        if transform is not None:
            channels = transform(mask, channels)
        for view in order:
            x = np.zeros((len(values), 21))
            if view != 'base':
                x[:, :6] = mask
            if view in channels:
                x[:, 6:9] = channels[view]
            multi = scales(x, k).reshape(len(k), 63)
            inputs = np.column_stack((base, multi)).astype('float32')
            assert np.isfinite(inputs).all()
            views[family+'_'+view] = inputs
    if 'mask' in order:
        np.testing.assert_array_equal(views['real_mask'], views['perm_mask'])
    else:
        for key in order:
            real = views['real_'+key][:, 25:].reshape(-1, 21)
            perm = views['perm_'+key][:, 25:].reshape(-1, 21)
            np.testing.assert_array_equal(real[:, :6], perm[:, :6])
    return dict(year=year, issue=k+1, events=f['events'], y=f['y'][f['ok']],
                gate=f['gate'][f['ok']], views=views)


def series(qc, cache, stop, order=VIEWS, transform=None):
    with np.load(qc, allow_pickle=False) as z:
        lat, stamp, field, dst = (z[key] for key in ('mlat', 'time', 'B', 'dst'))
    assert np.isfinite(lat).all()
    for year in range(2012, stop+1):
        a = joblib.load(cache / f'raw{year}.joblib')
        sel = (stamp >= np.datetime64(str(year))) & (stamp < np.datetime64(str(year+1)))
        np.testing.assert_array_equal(stamp[sel], a['time'])
        np.testing.assert_array_equal(dst[sel], a['dst'])
        assert np.all(np.diff(a['time']) == np.timedelta64(1, 'h'))
        yield pack(a, station_delta(field[sel]), lat, year, order, transform)


if __name__ == '__main__':
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:6])
    train_blocks(series(qc, cache, stop), out, start, VIEWS,
                 previous=Path(sys.argv[6]), reuse=REUSE, shared=('mask',))
