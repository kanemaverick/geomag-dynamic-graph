"""Matched low-latitude station summaries in four magnetic longitude sectors.

Use unfilled, signed hourly differences in nT. Each call processes one year
and one fixed network. The three snapshots own exactly the same stations.
Only NumPy and the standard library are required.
"""
import numpy as np


ARMS = ("M", "C", "B", "S", "L", "Y24")
PAIRS = (("C", "M"), ("B", "C"), ("S", "C"), ("S", "B"), ("S", "L"), ("S", "Y24"))
LAGS = (0, 1, 24)
WIDTHS = dict(zip(ARMS, (8, 13, 14, 16, 16, 16)))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def groups(main, mlat, mlon):
    """Fixed denominator membership in the original station order, -1 outside the pool."""
    active, lat, lon = map(np.asarray, (main, mlat, mlon))
    _require(active.ndim == 1 and active.dtype == bool and active.size
             and lat.shape == lon.shape == active.shape
             and np.isfinite(lat).all() and (abs(lat) <= 90).all()
             and np.isfinite(lon).all(), "station coordinates")
    g = np.floor(np.remainder(lon.astype(np.float64), 360.) / 90.).astype(np.int64)
    return np.where(active & (np.abs(lat) < 40.), g % 4, -1)


def _reduce(d, valid, hours, group, sizes):
    vals = d[hours]
    common = (group >= 0) & (valid[hours] & np.isfinite(vals)).all(axis=1)
    counts = np.column_stack([common[:, group == k].sum(axis=1) for k in range(4)])
    ready = (counts >= 2).all(axis=1)
    cover = np.divide(counts, sizes, out=np.zeros(counts.shape), where=sizes > 0)
    signal = np.zeros((len(hours), 3, 3), dtype=np.float64)
    if ready.any():
        z = np.empty((int(ready.sum()), 3, 4))
        for k in range(4):
            keep = group == k
            use = common[ready][:, keep]
            # Sort the finite common values ahead of sentinels. Both indices
            # address real observations, including for an even-sized sector.
            v = np.where(use[:, None, :], vals[ready][:, :, keep], np.inf)
            v.sort(axis=2)
            half = counts[ready, k, None]
            lo = np.take_along_axis(v, ((half - 1) // 2)[:, :, None], axis=2)[:, :, 0]
            hi = np.take_along_axis(v, (half // 2)[:, :, None], axis=2)[:, :, 0]
            z[:, :, k] = np.tanh(-((lo + hi) / 2.) / 10.)
        m = z.mean(axis=2)
        signal[ready, :, 0] = m
        signal[ready, :, 1] = np.sqrt(np.mean((z - m[:, :, None]) ** 2, axis=2))
        signal[ready, :, 2] = z.min(axis=2)
    return common, counts, ready, cover, signal


def station_terms(t, delta, valid, main, mlat, mlon, block_size=256):
    """Compute I, coverage and [mean, spread, minimum] at h, h−1 and h−24.

    t is an ordered, contiguous vector of issue hours within one calendar.
    delta and valid are indexed in hours since the start of that year.
    h = t−1. A difference at hour 0 cannot refer to this year's previous hour.
    """
    t, d, v = map(np.asarray, (t, delta, valid))
    group = groups(main, mlat, mlon)
    _require(t.ndim == 1 and t.size and t.dtype.kind in "iu" and type(block_size) is int
             and block_size > 0, "integer issue clock and positive block size")
    t = t.astype(np.int64)
    _require(d.ndim == 2 and d.shape == v.shape and v.dtype == bool
             and d.dtype == np.float64 and d.shape[1] == len(group), "station arrays")
    _require(t[0] >= 26 and t[-1] < len(d) and np.all(np.diff(t) == 1), "annual issue order")
    sizes = np.bincount(group[group >= 0], minlength=4)
    h = t - 1
    common = np.empty((len(t), len(group)), bool)
    counts = np.empty((len(t), 4), np.int64)
    ready = np.empty(len(t), bool)
    cover = np.empty((len(t), 4), np.float64)
    signal = np.empty((len(t), 3, 3), np.float64)
    for start in range(0, len(t), block_size):
        sl = slice(start, start + block_size)
        hours = h[sl, None] - np.array(LAGS)
        common[sl], counts[sl], ready[sl], cover[sl], signal[sl] = _reduce(
            d, v, hours, group, sizes)
    _require(np.isfinite(signal).all() and (counts <= sizes).all()
             and not signal[~ready].any(), "inconsistent sector support")
    return dict(h=h, group=group, sizes=sizes, common=common, count=counts,
                I=ready, coverage=cover, signal=signal)


def all_views(X8, t, delta, valid, main, mlat, mlon, block_size=256):
    """Keep the original eight columns intact, then append only the named terms."""
    base = np.asarray(X8, dtype=np.float64, order="C")
    info = station_terms(t, delta, valid, main, mlat, mlon, block_size)
    _require(base.shape == (len(info["I"]), 8) and np.isfinite(base).all(), "aligned eight columns")
    c = np.column_stack((base, info["I"], info["coverage"]))
    signal = info["signal"]
    views = dict(M=base, C=c, B=np.column_stack((c, signal[:, 0, 0])))
    for i, arm in enumerate(("S", "L", "Y24")):
        views[arm] = np.column_stack((c, signal[:, i]))
    return views, info
