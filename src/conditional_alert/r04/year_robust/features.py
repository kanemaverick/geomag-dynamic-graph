"""Fixed-width views and a masked, reproducible noise control."""
import numpy as np

from .core import require


W = (*range(25), *range(35, 39))
M = tuple(range(43, 49))
S = (*range(25, 35), *range(39, 43))


def pseudo_raw(year, t, mask):
    """Use absolute UTC hour as the random draw index even for excluded rows."""
    t = np.asarray(t)
    require(mask.shape == (len(t), 14) and mask.dtype.kind == "b" and len(t) > 0
            and t.ndim == 1 and t.dtype.kind in "iu" and t[0] >= 0 and
            (np.diff(t.astype(np.int64)) > 0).all() and t[-1] < 8784, "bad station mask or clock")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, int(year)])))
    raw = rng.standard_normal((int(t[-1])+1, 14))[t]
    return np.where(mask, raw, np.nan)


def fit_pseudo(raw):
    """Compute medians and population scales on the complete, eligible training rows."""
    require(raw.ndim == 2 and raw.shape[1] == 14 and len(raw) > 0
            and not np.isinf(raw).any(), "bad pseudo training")
    count = np.isfinite(raw).sum(0)
    fill = np.array([np.median(x[np.isfinite(x)]) if n else 0. for x,n in zip(raw.T,count)])
    dense = np.where(np.isfinite(raw), raw, fill)
    center = dense.mean(0)
    sd = dense.std(0)
    return dict(n=len(raw), count=count.tolist(), fill=fill.tolist(),
                center=center.tolist(), sd=sd.tolist(), locked=((sd < 1e-8) | (count == 0)).tolist())


def transform_pseudo(raw, params):
    dense = np.where(np.isfinite(raw), raw, params["fill"])
    z = (dense-params["center"]) / np.where(params["locked"], 1., params["sd"])
    z[:, np.asarray(params["locked"])] = 0.
    return z.clip(-8., 8.)


def view_x(x, view, noise=None):
    """Return all 49 positions, with inactive positions set to zero."""
    require(x.ndim == 2 and x.shape[1] == 49 and np.isfinite(x).all(), "bad matrix")
    require(view in ("W", "M", "S", "N42"), "unknown view")
    z = np.array(x, dtype=np.float64, order="C", copy=True)
    if view == "W":
        z[:, M] = 0.
    if view in ("W", "M"):
        z[:, S] = 0.
    if view == "N42":
        require(noise is not None and noise.shape == (len(x), 14)
                and np.isfinite(noise).all(), "bad noise")
        z[:, S] = noise
    else:
        require(noise is None, "noise in real view")
    require((np.abs(z) <= 8.).all(), "unscaled predictors")
    return z
