"""Fixed 49-column views with shared time keys and a masked noise control."""
import numpy as np

W = (*range(25), *range(35, 39))
M = tuple(range(43, 49))
S = (*range(25, 35), *range(39, 43))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate_x(x):
    check(x.ndim == 2 and x.shape[1] == 49 and x.dtype == np.dtype("float64") and
          len(x) > 0 and x.min() >= -8. and x.max() <= 8., "expected standardized X[N,49]")


def pseudo_raw(year, t, mask):
    """Use absolute hour positions within the year, including gaps and masked slots."""
    check(mask.shape == (len(t), 14) and mask.dtype.kind == "b" and len(t) > 0 and t[0] >= 0,
          "bad station mask")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, int(year)])))
    raw = rng.standard_normal((int(t[-1]) + 1, 14))[t]
    return np.where(mask, raw, np.nan)


def fit_pseudo(raw):
    """Fit the same median and population scale convention as the station columns."""
    check(raw.ndim == 2 and raw.shape[1] == 14 and len(raw) > 0 and not np.isinf(raw).any(),
          "bad pseudo training")
    count = np.isfinite(raw).sum(0)
    fill = np.array([np.median(x[np.isfinite(x)]) if n else 0.
                     for x, n in zip(raw.T, count)])
    dense = np.where(np.isfinite(raw), raw, fill)
    center = dense.mean(0)
    sd = dense.std(0)
    return dict(n=len(raw), count=count.tolist(), fill=fill.tolist(),
                center=center.tolist(), sd=sd.tolist(), locked=((sd < 1e-8) | (count == 0)).tolist())


def transform_pseudo(raw, params):
    dense = np.where(np.isfinite(raw), raw, params["fill"])
    z = (dense - params["center"]) / np.where(params["locked"], 1., params["sd"])
    z[:, np.asarray(params["locked"])] = 0.
    return z.clip(-8., 8.)


def view_x(x, view, noise=None):
    """Mask after standardization. The original slot numbers never change."""
    validate_x(x)
    check(view in ("W", "M", "S", "N42"), "unknown arm")
    z = np.array(x, order="C", copy=True)
    if view == "W":
        z[:, M] = 0.
    if view in ("W", "M"):
        z[:, S] = 0.
    if view == "N42":
        check(noise is not None and noise.shape == (len(x), 14), "pseudo width")
        z[:, S] = noise
    else:
        check(noise is None, "noise in real view")
    validate_x(z)
    return z
