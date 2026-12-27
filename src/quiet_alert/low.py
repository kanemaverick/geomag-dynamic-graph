import numpy as np


# Row-wise low/mid-latitude features from hourly station dH (nT).
# x: [N, 24, 68], oldest to newest; NaN means missing.
# lat: [68] magnetic latitude in degrees.


def _nanmean_time(block):
    # Mean over time axis 1; ignore missing values; all-missing -> NaN.
    valid = np.isfinite(block)
    cnt = valid.sum(axis=1)
    total = np.where(valid, block, 0.0).sum(axis=1)
    out = np.zeros_like(total, dtype=float)
    np.divide(total, cnt, out=out, where=cnt > 0)
    return np.where(cnt > 0, out, np.nan)


def _median_valid(v):
    # Row-wise median ignoring missing values; empty row -> 0.
    n, m = v.shape
    out = np.zeros(n, dtype=float)
    if m == 0:
        return out
    valid = np.isfinite(v)
    cnt = valid.sum(axis=1)
    ok = cnt > 0
    if not np.any(ok):
        return out
    sv = np.sort(np.where(valid, v, np.inf), axis=1)
    rows = np.nonzero(ok)[0]
    c = cnt[rows]
    lo = (c - 1) // 2
    hi = c // 2
    out[rows] = 0.5 * (sv[rows, lo] + sv[rows, hi])
    return out


def features(x, lat):
    x = np.asarray(x, dtype=float)
    lat = np.asarray(lat, dtype=float).reshape(-1)
    if x.ndim != 3:
        raise ValueError("x must have shape [N, 24, 68]")
    n = x.shape[0]
    k = 4
    if n == 0:
        return np.zeros((0, k), dtype=float)

    # Keep outputs finite even for extreme finite spikes; non-finite -> missing.
    x = x[:, -3:]
    x = np.where(np.isfinite(x), x, np.nan)
    x = np.clip(x, -1.0e4, 1.0e4)

    if lat.size != x.shape[2]:
        raise ValueError("lat length must match x station dimension")
    sel = np.isfinite(lat) & (np.abs(lat) <= 55.0)
    if not np.any(sel):
        return np.zeros((n, k), dtype=float)

    # Recent 3 h mean, most recent hour, and preceding 2 h mean per station.
    r3 = _nanmean_time(x[:, -3:, :])
    last1 = _nanmean_time(x[:, -1:, :])
    prior2 = _nanmean_time(x[:, -3:-1, :])
    acc = np.where(
        np.isfinite(last1) & np.isfinite(prior2),
        last1 - prior2,
        np.nan,
    )

    r = r3[:, sel]
    a = acc[:, sel]
    valid_r = np.isfinite(r)
    cnt = valid_r.sum(axis=1)

    # 1) Robust low/mid-latitude level: median recent 3 h dH (negative = decreasing).
    f1 = _median_valid(r)

    # 2) Signed multi-station coherence of the recent 3 h trend, tanh-scaled by 1 nT/h.
    coh_terms = np.tanh(-r)
    coh_sum = np.where(valid_r, coh_terms, 0.0).sum(axis=1)
    f2 = np.zeros(n, dtype=float)
    np.divide(coh_sum, cnt, out=f2, where=cnt >= 2)

    # 3) Recent turning: last hour minus preceding 2 h, robust across stations.
    f3 = _median_valid(a)

    # 4) Isolated negative outlier score: most-negative station excess over
    #    the spatial median, normalized by MAD (high = likely local noise).
    med = f1
    dev = np.abs(r - med[:, None])
    mad = _median_valid(dev)
    r_min = np.where(valid_r, r, np.inf).min(axis=1)
    r_min = np.where(np.isfinite(r_min), r_min, 0.0)
    excess = np.maximum(0.0, med - r_min)
    denom = 1.4826 * mad + 1.0
    f4 = np.zeros(n, dtype=float)
    np.divide(excess, denom, out=f4, where=cnt >= 3)
    f4 = np.clip(f4, 0.0, 5.0)

    out = np.column_stack((f1, f2, f3, f4))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
