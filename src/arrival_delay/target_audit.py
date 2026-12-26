import numpy as np


def targets(dst, ix, d):
    """Return net lead for each candidate t: -2, -1, 0, 1, or 2."""
    dst = np.asarray(dst, dtype=float)
    ix = np.asarray(ix, dtype=int)
    shape = ix.shape
    ts = ix.ravel()
    n = dst.size
    lead = np.full(ts.size, -1, dtype=int)
    for k, t in enumerate(ts):
        past = dst[t-23:t+1]
        if t < 23 or t >= n or not np.isfinite(past).all() or not (past > -50).all():
            raise ValueError("Invalid history")
        if t + d + 3 >= n or not np.isfinite(dst[t+1:t+d+4]).all():
            lead[k] = -2
            continue
        hits = np.flatnonzero(dst[t + 1:t + d + 4] <= -50.0)
        if hits.size == 0:
            continue
        e = t + 1 + int(hits[0])
        if e < t + 1 + d:
            continue
        lead[k] = e - (t + 1 + d)
    return lead.reshape(shape)


def weights(lead):
    """Map lead labels to float weights, preserving shape."""
    lead = np.asarray(lead)
    w = np.zeros(lead.shape, dtype=float)
    w = np.where(lead == -1, 1.0, w)
    w = np.where(lead == 0, 6.0, w)
    w = np.where((lead == 1) | (lead == 2), 12.0, w)
    return w
