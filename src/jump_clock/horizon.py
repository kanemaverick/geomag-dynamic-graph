"""Horizon labels for Dst <= -50 onset after a clean 24 h history."""
import numpy as np

TH = -50.0
H = 24


def labels(dst, ix):
    """Per candidate t: first crossing distance e-t, 0 none, -1 censored."""
    dst = np.asarray(dst, dtype=float)
    if dst.ndim != 1:
        raise ValueError("dst must be one-dimensional")
    ix = np.asarray(ix)
    if ix.dtype.kind not in "iu":
        if not np.all(np.isfinite(ix)) or not np.all(ix == np.floor(ix)):
            raise ValueError("ix must contain integer indices")
    ix = ix.astype(np.int64)
    n = dst.size
    flat = ix.ravel()
    out = np.empty(flat.size, dtype=np.int64)
    for k, t in enumerate(flat):
        t = int(t)
        if t < H - 1 or t >= n:
            raise ValueError("candidate lacks 24 valid history hours")
        hist = dst[t - H + 1:t + 1]
        if not np.all(np.isfinite(hist) & (hist > TH)):
            raise ValueError("candidate lacks 24 valid history hours")
        # Censor if full 24 h follow-up is outside the year or incomplete.
        if t + H >= n:
            out[k] = -1
            continue
        win = dst[t + 1:t + H + 1]
        if not np.all(np.isfinite(win)):
            out[k] = -1
            continue
        hits = np.flatnonzero(win <= TH)
        out[k] = int(hits[0]) + 1 if hits.size else 0
    return out.reshape(ix.shape) if ix.ndim else int(out[0])


def bins(d):
    """Map distances to -1 censored, 0 none, 1 short, 2 mid, 3 far."""
    a = np.asarray(d)
    scalar = a.ndim == 0
    a = np.atleast_1d(a)
    out = np.full(a.shape, 0, dtype=np.int8)
    out[a == -1] = -1
    out[(a >= 1) & (a <= 3)] = 1  # d in {2,3} gives net lead >= 1 h
    out[(a >= 4) & (a <= 6)] = 2
    out[(a >= 7) & (a <= 24)] = 3
    return int(out[0]) if scalar else out
