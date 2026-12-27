"""Directional agreement and participation within a latitude band."""
import warnings

import numpy as np

from common_field import HELMERT

VIEWS = ('mask', 'net', 'direction', 'extent', 'joint')


def ratios(x, valid):
    # x: row, station, time scale, component. A valid zero counts towards m.
    a = np.where(valid[:, :, None, None], x, 0.)
    m = valid.sum(axis=1)[:, None, None]
    total = abs(a).sum(axis=1)
    square = (a*a).sum(axis=1)
    c = np.divide(abs(a.sum(axis=1)), total, out=np.zeros_like(total),
                  where=(total > 0) & (m >= 2))
    effective = np.divide(total**2, square, out=np.zeros_like(square), where=square > 0)
    e = np.divide(effective-1., m-1, out=np.zeros_like(square), where=(m >= 2) & (square > 0))
    c, e = c.clip(0., 1.), e.clip(0., 1.)
    return c, e, c*e


def summarize(paths):
    windows = []
    for width in (2, 4, 6):
        x = paths[:, :, -width:, :]
        windows.append(np.stack((x.sum(axis=2), abs(x).mean(axis=2)), axis=-1))
    return np.stack(windows, axis=2)


def pool(values, valid, bands):
    q, stats = [], []
    for band in range(3):
        select = bands == band
        assert select.any()
        keep = valid[:, select]
        n = keep.sum(axis=1)
        q.append(n/select.sum())
        v = values[:, select]
        c, e, d = ratios(v[..., 0], keep)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            net = np.nanmedian(np.arcsinh(v/10.), axis=1)
        first = net[..., 0]
        views = np.stack([net] + [np.stack((first, z), axis=-1) for z in (c, e, d)], axis=1)
        stats.append(np.where((n >= 2)[:, None, None, None], views.reshape(len(n), 4, 3, 6), 0.))
    out = np.zeros((len(values), 5, 3, 21))
    out[:, :, :, :3] = np.column_stack(q)[:, None, None, :]
    out[:, 1:, :, 3:] = (HELMERT @ np.stack(stats, axis=-2)).reshape(len(values), 4, 3, 18)
    assert np.isfinite(out).all()
    return out
