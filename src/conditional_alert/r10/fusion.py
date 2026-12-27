"""Build nested risk, wind and low-latitude response designs on one UTC year."""
import numpy as np


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def common_stations(t, delta, valid, main, mlat):
    """Return membership, count, availability and response at the latest visible hour.

    The station clock starts at zero on January 1. The issue at t can see h=t-1.
    Each station must pass all three time checks, even for the current response.
    """
    t, delta, valid, main, mlat = map(np.asarray, (t, delta, valid, main, mlat))
    _check(delta.ndim == 2 and valid.shape == delta.shape and valid.dtype == bool
           and delta.dtype.kind == "f", "station observations")
    _check(main.dtype == bool and main.shape == mlat.shape == (delta.shape[1],)
           and np.isfinite(mlat).all(), "main network or latitude")
    _check(t.ndim == 1 and len(t) and t.dtype.kind == "i" and t[0] >= 25
           and t[-1] <= len(delta) and (np.diff(t) == 1).all(), "one ordered issue clock")
    h = t - 1
    common = np.broadcast_to(main & (np.abs(mlat) < 40.), (len(t), len(main))).copy()
    for lag in (0, 1, 24):
        common &= valid[h - lag] & np.isfinite(delta[h - lag])
    count = common.sum(axis=1)
    ready = count >= 2
    s = np.zeros(len(t), dtype=np.float64)
    if ready.any():
        values = np.where(common[ready], delta[h[ready]], np.nan)
        s[ready] = np.tanh(-np.nanmedian(values.astype(np.float64, copy=False), axis=1) / 10.)
    return dict(common=common, count=count, I=ready, s=s)


def wind_terms(W):
    """Read the unstandardized compact 29-column array at issue time."""
    W = np.asarray(W, dtype=np.float64)
    _check(W.ndim == 2 and len(W) and W.shape[1] == 29, "compact wind columns")
    u, v, p = W[:, 14], W[:, 15], W[:, 27]
    _check(np.isfinite(W[:, [14, 15, 27]]).all(), "nonfinite wind input")
    return np.tanh(v / 15.), np.tanh((u - (v - u) / 2.) / 5.), np.tanh(p)


def design(F, W, I, s):
    """Append four shared columns and three response columns. Do this before filtering."""
    F, I, s = np.asarray(F), np.asarray(I), np.asarray(s)
    _check(F.dtype == np.float64 and F.ndim == 2 and F.shape[1] == 5
           and np.isfinite(F).all(), "baseline five columns")
    _check(I.shape == s.shape == (len(F),) and I.dtype == bool
           and np.isfinite(s).all() and (np.abs(s) <= 1.).all()
           and (s[~I] == 0.).all(), "common station support")
    g, r, p = wind_terms(W)
    _check(len(g) == len(F), "wind time alignment")
    return np.column_stack((F, I, g, r, p, s, s*g, s*p))


def columns(X, model):
    """Use one common matrix. The two policy variants use their parent scores."""
    n = {"F": 5, "G": 9, "P": 12}
    _check(model in n and X.ndim == 2 and X.shape[1] == 12 and X.dtype == np.float64,
           "expected one of three score models and a full design")
    return np.ascontiguousarray(X[:, :n[model]])
