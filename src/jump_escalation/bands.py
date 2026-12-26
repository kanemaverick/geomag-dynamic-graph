import numpy as np


def ordinal(p):
    # Cumulative probabilities for short, mid, and far bands.
    p = np.atleast_2d(np.asarray(p, dtype=float))
    return np.cumsum(p[:, 1:], axis=1)


def rps(p, y):
    # Mean squared error of cumulative probabilities against truth.
    p = np.atleast_2d(np.asarray(p, dtype=float))
    y = np.asarray(y).reshape(-1)
    cp = ordinal(p)
    truth = (y[:, None] >= 1) & (y[:, None] <= np.arange(1, 4))
    return np.mean((cp - truth) ** 2, axis=1)


def tilt(p, q):
    # Replace mid-band mass; rescale other bands proportionally.
    p = np.atleast_2d(np.asarray(p, dtype=float))
    q = np.asarray(q, dtype=float).reshape(-1)
    out = p.copy()
    other = p[:, [0, 1, 3]]
    den = other.sum(axis=1, keepdims=True)
    fallback = np.full_like(other, 1.0 / 3.0)
    share = np.divide(other, den, out=fallback.copy(), where=den > 0)
    out[:, [0, 1, 3]] = share * (1.0 - q)[:, None]
    out[:, 2] = q
    return out


def blend(p, r):
    # Equal-weight linear pool, finite row-wise normalization.
    p = np.atleast_2d(np.asarray(p, dtype=float))
    r = np.atleast_2d(np.asarray(r, dtype=float))
    p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)
    r = np.where(np.isfinite(r) & (r > 0.0), r, 0.0)
    s = 0.5 * (p + r)
    total = s.sum(axis=1, keepdims=True)
    fallback = np.full_like(s, 1.0 / s.shape[1])
    return np.divide(s, total, out=fallback.copy(), where=total > 0.0)


def calibration(p, y):
    # Bin mid-band scores; report count, mean score, and observed rate.
    p = np.atleast_2d(np.asarray(p, dtype=float))
    y = np.asarray(y).reshape(-1)
    score = np.clip(p[:, 2], 0.0, 1.0)
    edges = np.array([0.0, 0.05, 0.1, 0.2, 0.5, 1.0])
    idx = np.digitize(score, edges[1:-1], right=False)
    hit = (y == 2).astype(float)
    out = np.zeros((5, 3), dtype=float)
    for b in range(5):
        mask = idx == b
        n = int(mask.sum())
        out[b, 0] = n
        if n:
            out[b, 1] = score[mask].mean()
            out[b, 2] = hit[mask].mean()
        else:
            out[b, 1] = np.nan
    return out
