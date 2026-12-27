"""Fixed-width views for a one-hour arrival experiment. No outcome enters the features."""
import warnings

import numpy as np

BLOCK = 4096
W = (*range(25), *range(35, 39))
R = (*range(25, 35), *range(39, 43))
VIEWS = ("W", "L", "C", "S", "D", "Pnear", "Pfar", "N42")
OFFSETS = {"D": np.arange(24, 169, 24), "Pnear": np.arange(12, 157, 24),
           "Pfar": np.arange(36, 181, 24)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def blocks(n):
    for start in range(0, n, BLOCK):
        yield slice(start, min(start + BLOCK, n))


def old(year, t, W_std, delta, mlat, main, params, station_features):
    """Align the old response and its coverage, without shifting the wind or Dst."""
    t, w = np.asarray(t), np.asarray(W_std)
    require(w.shape == (len(t), 29) and np.isfinite(w).all(), "wind")
    require(np.array_equal(main, params["selected"]), "wrong network")
    part = station_features(year, t, delta, mlat, main, lag=1)
    require(np.array_equal(part["station_h"], t - 2), "lag")
    raw = np.empty((len(t), 49), dtype=np.float64)
    raw[:, W] = 0.
    raw[:, R] = part["response"]
    raw[:, 43:] = part["coverage"]
    fill, center, sd, locked = [np.asarray(params[k]) for k in ("fill", "center", "std", "locked")]
    require(all(v.shape == (49,) for v in (fill, center, sd, locked)) and locked.dtype == bool
            and not np.isinf(raw).any() and np.all(sd[~locked] > 0.), "old transform")
    x = (np.where(np.isfinite(raw), raw, fill) - center) / np.where(locked, 1., sd)
    x[:, locked] = 0.
    np.clip(x, -8., 8., out=x)
    x[:, W] = w
    require(np.isfinite(x).all(), "old features")
    return x


def median(a, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def aggregate(v, n):
    md = median(v, 1)
    mad = median(np.abs(v - md[:, None]), 1)
    frac = (v < 0.).sum(1) / np.maximum(n, 1)
    out = np.column_stack((md, mad, frac))
    out[n < 2] = np.nan
    return out


def latest(year, t, delta, mlat, main, arms):
    """Use h=t-1; the three historical medians share the same fallback mask."""
    t, d, lat, main = map(np.asarray, (t, delta, mlat, main))
    n = len(t)
    choose = set(arms)
    require(n and t.ndim == 1 and t.dtype.kind in "iu" and t.min() >= 1 and
            t.max() <= len(d) and (np.diff(t.astype(np.int64)) > 0).all(), "order")
    require(choose and choose <= set(VIEWS) and d.ndim == 2 and
            main.dtype == bool and main.shape == lat.shape == (d.shape[1],) and
            np.isfinite(lat).all() and (np.abs(lat) <= 90).all(), "views or stations")
    h = t.astype(np.int64) - 1
    count = np.zeros((n, 3), dtype=np.int64)
    correct = np.zeros_like(count)
    bands = np.searchsorted([40., 60.], np.abs(lat), side="right")
    band_n = np.bincount(bands[main], minlength=3)
    values = {k: np.full((n, 9), np.nan) for k in VIEWS[3:] if k in choose}
    for b in range(3):
        if not band_n[b]:
            continue
        v = np.asarray(d[:, main & (bands == b)], dtype=np.float64)
        v[~np.isfinite(v)] = np.nan
        for start in range(0, n, 512):
            sl = slice(start, start + 512)
            z = h[sl]
            current = v[z]
            ok = np.isfinite(current)
            support = ok.sum(1)
            count[sl, b] = support
            med = {}
            for arm, offsets in OFFSETS.items():
                ix = z[:, None] - offsets
                prior = v[np.maximum(ix, 0)]
                prior[ix < 0] = np.nan
                ok &= np.isfinite(prior).sum(1) >= 4
                if arm in choose:
                    med[arm] = median(prior, 1)
            correct[sl, b] = ok.sum(1)
            for arm in values:
                if arm == "N42":
                    continue
                a = current if arm == "S" else current - np.where(ok, med[arm], 0.)
                values[arm][sl, 3*b:3*b+3] = aggregate(a, support)
    if "N42" in values:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, int(year)])))
        noise = rng.standard_normal((len(d), 9))[h]
        values["N42"] = np.where(np.repeat(count >= 2, 3, axis=1), noise, np.nan)
    cover = np.empty((n, 6), dtype=np.float64)
    cover[:, ::2] = count / np.maximum(band_n, 1)
    cover[:, 1::2] = correct / np.maximum(band_n, 1)
    return cover, values, dict(count=count, correctable=correct, band_n=band_n)


def raw_new(cover, values, view):
    require(view in VIEWS and cover.shape == (len(cover), 6), "new columns")
    a = values[view] if view in VIEWS[3:] else np.full((len(cover), 9), np.nan)
    return np.ascontiguousarray(np.column_stack((cover, a)), dtype=np.float64)


def fit_scale(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    require(len(a) and a.shape == (len(a), 15) and not np.isinf(a).any(), "scale rows")
    observed = np.isfinite(a)
    fill = np.where(observed.any(0), median(a, 0), 0.)
    v = np.where(observed, a, fill)
    std = v.std(axis=0)
    return dict(fill=fill, center=v.mean(0), std=std, locked=(std < 1.e-8) | ~observed.any(0))


def design(old49, a, scale, view):
    n = len(old49)
    require(view in VIEWS and old49.shape == (n, 49) and a.shape == (n, 15) and
            np.isfinite(old49).all() and not np.isinf(a).any(), "design")
    locked = scale["locked"]
    vals = np.where(np.isfinite(a), a, scale["fill"])
    z = (vals - scale["center"]) / np.where(locked, 1., scale["std"])
    z[:, locked] = 0.
    x = np.zeros((n, 64), dtype=np.float64)
    if view == "W":
        x[:, W] = old49[:, W]
    else:
        x[:, :49] = old49
    if view not in ("W", "L"):
        end = 6 if view == "C" else 15
        x[:, 49:49+end] = np.clip(z[:, :end], -8., 8.)
    require(np.isfinite(x).all(), "nonfinite")
    return x


def targets(t, Z):
    t, z = np.asarray(t), np.asarray(Z, dtype=np.float64)
    require(t.shape == z.shape == (len(t),) and len(t) >= 4 and
            np.array_equal(t, np.arange(61, 61 + len(t))), "continuous issue rows")
    out = np.full((len(t), 4), np.nan)
    out[:-3] = np.lib.stride_tricks.sliding_window_view(z, 4)
    return out


def checked(x):
    a = np.ascontiguousarray(x, dtype=np.float64)
    require(a.ndim == 2 and a.shape[1] == 64 and len(a) and np.isfinite(a).all(), "inputs")
    return a


def with_bias(x):
    b = np.empty((len(x), 65))
    b[:, 0], b[:, 1:] = 1., x
    return b


def solve(a, b):
    f = np.linalg.cholesky(a)
    return np.linalg.solve(f.T, np.linalg.solve(f, b))


def fit_ridge(X, y):
    x, y = checked(X), np.ascontiguousarray(y, dtype=np.float64)
    require(y.shape == (len(x), 4) and np.isfinite(y).all(), "increments")
    a = np.eye(65) * 10.
    a[0, 0] = 0.
    b = np.zeros((65, 4))
    for sl in blocks(len(x)):
        v = with_bias(x[sl])
        a += v.T @ v
        b += v.T @ y[sl]
    coef = solve(a, b)
    grad = np.max(np.abs(a @ coef - b))
    require(grad <= 1e-10 * max(1., np.abs(b).max()), "ridge solve")
    return dict(coef=coef, steps=1, gradient_inf=float(grad))


def linear(model, X):
    x = checked(X)
    b = model["coef"]
    out = np.empty((len(x),) + b.shape[1:])
    for sl in blocks(len(x)):
        out[sl] = with_bias(x[sl]) @ b
    require(np.isfinite(out).all(), "linear predictor")
    return out


def predict_ridge(model, X, D):
    d = np.asarray(D, dtype=np.float64)
    require(d.shape == (len(X),) and np.isfinite(d).all(), "base")
    return linear(model, X) + d[:, None]


def expit(z):
    return np.exp(-np.logaddexp(0., -z))


def rank(pred):
    require(pred.shape == (len(pred), 4) and np.isfinite(pred).all(), "absolute forecasts")
    return expit((-50. - pred[:, 1:].min(1)) / 10.)


def objective(x, y, coef, full=True):
    val = 5. * np.dot(coef[1:], coef[1:])
    if full:
        g = 10. * coef
        g[0] = 0.
        h = np.eye(65) * 10.
        h[0, 0] = 0.
    for sl in blocks(len(x)):
        v = with_bias(x[sl])
        z = v @ coef
        val += np.logaddexp(0., np.where(y[sl] > 0., -z, z)).sum()
        if full:
            p = expit(z)
            g += v.T @ (p - y[sl])
            h += v.T @ (v * (p * (1. - p))[:, None])
    return (val, g, h) if full else val


def fit_logit(X, y):
    x, y = checked(X), np.ascontiguousarray(y, dtype=np.float64)
    require(y.shape == (len(x),) and np.isin(y, [0., 1.]).all() and
            0 < y.sum() < len(y), "two binary classes required")
    b = np.zeros(65)
    for it in range(81):
        val, g, h = objective(x, y, b)
        grad = float(np.max(np.abs(g)))
        if grad <= 1.e-7:
            return dict(coef=b, steps=it, gradient_inf=grad)
        if it == 80:
            break
        step = solve(h, g)
        descent = np.dot(g, step)
        slack = 64. * np.finfo(float).eps * max(1., abs(val))
        for j in range(33):
            rate = 2.**(-j)
            proposal = b - rate * step
            if objective(x, y, proposal, False) <= val - 1.e-4 * rate * descent + slack:
                b = proposal
                break
        else:
            raise ArithmeticError("line search")
    raise ArithmeticError("iteration limit")


def predict_logit(model, X):
    require(model["coef"].shape == (65,), "logit parameters")
    return expit(linear(model, X))
