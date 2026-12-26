"""Causal spatial contrasts, folding and negative controls."""
from pathlib import Path
import sys
import warnings
import joblib
import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / 'async_alert'))
from align_data import frame

VIEWS = ('base', 'mask', 'legacy', 'space', 'shuffle')


def station_delta(field):
    h = np.hypot(field[:, :, 0], field[:, :, 1])
    return np.arcsinh(np.diff(h, axis=0, prepend=np.nan) / 10.)


def scramble(delta, seed):
    # Randomly reassign only the observed values in each hour.
    rng = np.random.default_rng(seed)
    out = delta.copy()
    for x in out:
        valid = np.isfinite(x)
        x[valid] = rng.permutation(x[valid])
    return out


def spatial(delta, lat, lon, time):
    phase = (time.astype('datetime64[h]').astype(np.int64) % 24)[:, None] * np.pi/12
    phase = phase + np.deg2rad(lon)[None, :]
    bands = np.digitize(abs(lat), [40, 60])
    cover, channels = [], []
    for group in range(3):
        select = bands == group
        x = delta[:, select]
        good = np.isfinite(x)
        count = good.sum(axis=1)
        n = count.clip(min=1)
        cover.append(count / select.sum())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(x, axis=1)
            diff = x - med[:, None]
            mad = np.nanmedian(abs(diff), axis=1)
        features = [med, np.nansum(abs(x), axis=1)/n, (x < 0).sum(axis=1)/n, mad]
        for trig in (np.cos, np.sin):
            features.append(np.nansum(diff * trig(phase[:, select]), axis=1)/n)
        channels.extend(np.where(count >= 2, col, 0.) for col in features)
    return np.column_stack(cover + channels)


def scales(x, k):
    assert k.min() >= 5
    return np.stack((x[k], (x[k-1]+x[k-2])/2, (x[k-3]+x[k-4]+x[k-5])/3), axis=1)


def pack(a, delta, lat, lon, year):
    f = frame(a, 'dst1')
    k = f['k'][f['ok']]
    assert np.all(f['d'] == 1) and np.all(f['s'] == 0) and np.all(f['w'] == 0)
    assert np.array_equal(f['history'][:, 0], a['dst'][f['k']-1])
    real = scales(spatial(delta, lat, lon, a['time']), k)
    shuffled = scales(spatial(scramble(delta, 42+year), lat, lon, a['time']), k)
    np.testing.assert_array_equal(real[:, :, :3], shuffled[:, :, :3])
    old = np.zeros_like(real)
    old[:, :, 3:] = scales(a['x'][:, 25:43], k)
    mask = real.copy()
    mask[:, :, 3:] = 0
    base = f['x'][f['ok'], :25]
    views = {}
    for key, station in zip(VIEWS, (np.zeros_like(real), mask, old, real, shuffled)):
        views[key] = np.column_stack((base, station.reshape(len(k), -1))).astype('float32')
        assert np.isfinite(views[key]).all()
    return dict(year=year, issue=k+1, events=f['events'], y=f['y'][f['ok']],
                gate=f['gate'][f['ok']], views=views)


def blocks(qc, cache, stop):
    with np.load(qc, allow_pickle=False) as z:
        lat, lon, stamp, field, dst = (z[key] for key in ('mlat', 'lon', 'time', 'B', 'dst'))
    assert np.isfinite(lat).all() and np.isfinite(lon).all()
    for year in range(2012, stop+1):
        a = joblib.load(cache / f'raw{year}.joblib')
        sel = (stamp >= np.datetime64(str(year))) & (stamp < np.datetime64(str(year+1)))
        np.testing.assert_array_equal(stamp[sel], a['time'])
        np.testing.assert_array_equal(dst[sel], a['dst'])
        assert np.all(np.diff(a['time']) == np.timedelta64(1, 'h'))
        yield pack(a, station_delta(field[sel]), lat, lon, year)
