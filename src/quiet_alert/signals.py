"""Training inputs. Each station statistic only uses the last three differences."""
import sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import low
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'station_gain'))
from models import segment, sw_linear, DEFAULT
from inputs import quiet


def quartile(block):
    """Vectorized linear 75th percentile over valid hours and stations."""
    a = block.reshape(len(block), -1)
    if a.shape[1] == 0:
        return np.zeros(len(block))
    n = np.isfinite(a).sum(1)
    pos = np.maximum(0, n-1)*.75
    x = np.sort(np.nan_to_num(a, nan=np.inf), axis=1)
    i = np.arange(len(a))
    lo = x[i, np.floor(pos).astype(int)]
    hi = x[i, np.ceil(pos).astype(int)]
    lo[n == 0] = hi[n == 0] = 0.
    return lo + (hi-lo)*(pos % 1)


def polar_features(x, lat):
    r = x[:, -3:]
    high = quartile(abs(r[:, :, abs(lat) >= 55]))
    fall = quartile(np.maximum(0., -r[:, :, abs(lat) <= 40]))
    north = quartile(abs(r[:, :, lat >= 55]))
    south = quartile(abs(r[:, :, lat <= -55]))
    return np.column_stack([high, fall, np.minimum(high, fall), np.minimum(north, south)])


def station(x, lat):
    now = x[:, -1, abs(lat) <= 55]
    med = low._median_valid(now)
    mad = low._median_valid(abs(now-med[:, None]))
    return np.column_stack([low.features(x, lat), polar_features(x, lat),
                            np.maximum(0., med), mad])


def gate(dst, bz, ix):
    recent = bz[ix[:, None]-np.arange(3)]
    return (np.isfinite(recent).all(1) & (recent.max(1) >= 0)
            & (dst[ix-6]-dst[ix] < 10))


def design(a, lag=0):
    idx = a['ix']
    assert idx.min() >= 59 and lag in (0, 1)
    window = idx[:, None]-np.arange(24)
    base = sw_linear.features({k: np.nan_to_num(a[k][window], nan=v) for k, v in DEFAULT.items()})
    j = idx[:, None]-np.array([2, 1, 0])-lag
    extra = np.vstack([station(a['delta'][j[i:i+2048]], a['mlat'])
                       for i in range(0, len(idx), 2048)])
    result = np.column_stack([base, extra])
    assert np.isfinite(result).all() and result.shape == (len(idx), 35)
    return result


def pack(a, lag=0):
    return {'x': design(a, lag), 'ix': a['ix'], 'dst': a['dst'], 'time': a['time'],
            'g': gate(a['dst'], a['bz'], a['ix']), 'events': a['events']}


def split(data, start, stop):
    """Apply segment margins before using a cached causal feature matrix."""
    time = data['time']
    lo, hi = np.searchsorted(time, np.array([str(start), str(stop)], dtype='datetime64[Y]'))
    assert time[lo] == np.datetime64(str(start))
    assert time[hi-1]+np.timedelta64(1, 'h') == np.datetime64(str(stop))
    d = data['dst'][lo:hi]
    clean = quiet(d)
    events = np.flatnonzero((d <= -50) & np.r_[False, clean[:-1]])
    ix = data['ix']
    keep = (ix >= lo+59) & (ix < hi-3)
    ix = ix[keep]-lo
    assert np.array_equal(ix, np.flatnonzero(clean[59:-3])+59)
    return dict(x=data['x'][keep], ix=ix, time=time[lo:hi], dst=d,
                g=data['g'][keep], events=events)


def subset(x, name):
    z = x.copy()
    if name == 'base':
        z[:, 25:] = 0.
    elif name == 'low':
        z[:, 29:] = 0.
    elif name == 'polar':
        z[:, 25:29] = 0.
        z[:, 33:] = 0.
    else:
        assert name == 'joint'
    return z


def fit(train):
    y = np.isin(train['ix'][:, None]+[1, 2, 3], train['events'])
    assert y.sum(1).max() == 1
    w = 1. + y @ np.array([5., 11., 11.])
    scale = StandardScaler().fit(train['x'])
    x = scale.transform(train['x'])
    models = {}
    for mode in ('base', 'low', 'polar', 'joint'):
        lr = LogisticRegression(solver='liblinear', C=.1, random_state=42, max_iter=1000)
        models[mode] = lr.fit(subset(x, mode), y.any(1), sample_weight=w/w.mean())
    return scale, models


def predict(data, fitted):
    scale, models = fitted
    x = scale.transform(data['x'])
    s = {m: model.predict_proba(subset(x, m))[:, 1] for m, model in models.items()}
    s['retune'] = s['base']
    return s
