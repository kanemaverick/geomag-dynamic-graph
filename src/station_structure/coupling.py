"""Immediate station reversals conditioned on changes in southward IMF."""
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np

from excursion import rearrange, train_blocks
from geo_inputs import frame
from vector_field import increments

VIEWS = ('main', 'cover', 'square', 'wind', 'coupled')


def driver(bz, k):
    assert k.min() >= 1 and k.max() < len(bz)
    pair = bz[k[:, None] + np.array([-1, 0])].astype(float)
    ok = np.isfinite(pair).all(axis=1)
    u = np.where(ok[:, None], np.maximum(-pair, 0.), 0.) / 5.
    return np.column_stack((ok, np.tanh(u), np.tanh(u[:, 1]-u[:, 0])))


def station(delta, k, lat, year):
    assert k.min() >= 2 and k.max() < len(delta) and np.all(np.diff(k) > 0)
    valid = np.isfinite(delta[k-1]).all(axis=2) & np.isfinite(delta[k]).all(axis=2)
    prev = np.tanh(delta[k-1, :, 0]/20.)
    now = np.tanh(delta[k]/20.)
    reversal = np.minimum(prev.clip(min=0), (-now[:, :, 0]).clip(min=0))
    values = np.dstack((prev, now, reversal))
    values[~valid] = np.nan
    bands = np.digitize(abs(lat), [40, 60])

    def aggregate(x):
        out = []
        for band in range(3):
            use = bands == band
            assert use.any()
            n = valid[:, use].sum(axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                med = np.nanmedian(x[:, use, :4], axis=1)
            mean = np.nansum(x[:, use, 4], axis=1) / n.clip(min=1)
            stats = np.column_stack((med, mean))
            out.append(np.column_stack((n/use.sum(), np.where((n >= 2)[:, None], stats, 0.))))
        return np.stack(out, axis=1)

    real = aggregate(values)
    perm = aggregate(rearrange(values, valid, np.random.default_rng(42+year)))
    np.testing.assert_array_equal(real[:, :, 0], perm[:, :, 0])
    return real, perm


def compose(base, wind, obs):
    assert base.shape == (len(obs), 25) and obs.shape[1:] == (3, 6)
    main = np.column_stack((base, wind, obs.reshape(len(obs), 18)))
    t, q = obs[:, :, -1], obs[:, :, 0]
    s = wind[:, 3:4]
    terms = (np.zeros_like(t), q*s, t*t, s*wind[:, [3, 1, 2]], t*s)
    views = {name: np.column_stack((main, a)).astype('float32')
             for name, a in zip(VIEWS, terms, strict=True)}
    assert all(np.isfinite(x).all() for x in views.values())
    return views


def blocks(qc, cache, stop):
    with np.load(qc, allow_pickle=False) as z:
        lat, stamp, field, dst, bz = (z[key] for key in ('mlat', 'time', 'B', 'dst', 'bz'))
    assert np.isfinite(lat).all()
    for year in range(2012, stop+1):
        a = joblib.load(cache / f'raw{year}.joblib')
        sel = (stamp >= np.datetime64(str(year))) & (stamp < np.datetime64(str(year+1)))
        np.testing.assert_array_equal(stamp[sel], a['time'])
        np.testing.assert_array_equal(dst[sel], a['dst'])
        assert np.all(np.diff(a['time']) == np.timedelta64(1, 'h'))
        raw = bz[sel]
        observed = np.isfinite(raw)
        np.testing.assert_array_equal(raw[observed], a['wind']['bz'][observed])
        f = frame(a, 'dst1')
        k = f['k'][f['ok']]
        assert np.all(f['d'] == 1) and np.all(f['w'] == 0) and np.all(f['s'] == 0)
        np.testing.assert_array_equal(f['history'][:, 0], a['dst'][f['k']-1])
        wind = driver(raw, k)
        groups = station(increments(field[sel]), k, lat, year)
        views = {}
        for tag, obs in zip(('real', 'perm'), groups, strict=True):
            for view, x in compose(f['x'][f['ok'], :25], wind, obs).items():
                views[tag+'_'+view] = x
        yield dict(year=year, issue=k+1, events=f['events'], y=f['y'][f['ok']],
                   gate=f['gate'][f['ok']], views=views)


if __name__ == '__main__':
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:6])
    assert len(sys.argv) == 6 and (start, stop) in ((2015, 2021), (2022, 2024))
    train_blocks(blocks(qc, cache, stop), out, start, VIEWS)
