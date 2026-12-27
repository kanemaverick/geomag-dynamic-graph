"""Auditable low-latitude sector summaries and fixed-baseline logistic corrections."""
import numpy as np


def regions(mlat, mlon):
    """Fixed 68-station order, latitude and longitude in magnetic degrees."""
    lat, lon = _vector(mlat), _vector(mlon)
    _check(lat.shape == lon.shape == (68,) and np.all(np.abs(lat) <= 90), "coordinates")
    sec = np.minimum((np.mod(lon, 360.) // 90.).astype(np.int64), 3)
    return np.where(np.abs(lat) < 40., sec, -1)


def _median_rows(delta, valid, mask):
    """Ignore invalid positions. Empty rows have zero summary and a separate count."""
    v = np.where(valid[:, mask], delta[:, mask], np.inf)
    n = np.sum(valid[:, mask], axis=1)
    v.sort(axis=1)
    ok = np.flatnonzero(n > 0)
    d = np.zeros(len(n))
    ix = n[ok] // 2
    d[ok] = -0.5 * (v[ok, ix] + v[ok, (n[ok] - 1) // 2])
    return n, d


def reduce_sectors(delta, valid, group):
    """Pool, three-of-four and four-of-four drops on the same observed support."""
    d = np.asarray(delta, dtype=np.float64)
    v, g = np.asarray(valid), np.asarray(group)
    _check(d.ndim == 2 and d.shape[1] == 68 and v.shape == d.shape, "station rows")
    _check(g.shape == (68,) and np.isin(g, [-1, 0, 1, 2, 3]).all(), "group IDs")
    _check(np.isin(v, [0, 1]).all(), "valid bits")
    mask = v.astype(bool) & np.isfinite(d)
    by = [_median_rows(d, mask, g == j) for j in range(4)]
    counts = np.column_stack([a[0] for a in by])
    drops = np.column_stack([a[1] for a in by])
    ready = np.all(counts >= 2, axis=1)
    _, pool = _median_rows(d, mask, g >= 0)
    ordered = np.sort(drops, axis=1)

    def positive(value):
        return np.where(ready, np.maximum(0., value), 0.)

    return dict(I=ready, counts=counts, d=drops, P=positive(pool),
                Q=positive(ordered[:, 1]), Q4=positive(ordered[:, 0]))


def _ready(I):
    ready = np.asarray(I)
    _check(ready.ndim == 1 and np.isin(ready, [0, 1]).all(), "readiness")
    return ready.astype(bool)


def _log_drop(v, I):
    ready = _ready(I)
    v = _vector(v)
    _check(v.shape == ready.shape and np.all(v >= 0), "aligned nonnegative drops")
    return np.log1p(v), ready


def scale(v, I):
    """Supply fit rows only. A zero scale disables the amplitude column."""
    u, ready = _log_drop(v, I)
    if not ready.any():
        return 0.
    s = float(np.sqrt(np.mean(u[ready] ** 2)))
    return s if s >= 1.e-8 else 0.


def column(v, I, s):
    u, ready = _log_drop(v, I)
    _check(np.isfinite(s) and s >= 0, "valid scale")
    if s < 1.e-8:
        return np.zeros_like(u)
    return np.where(ready, np.clip(u / s, 0., 8.), 0.)


def matrix(I, x):
    ready = _ready(I)
    x = _vector(x)
    _check(ready.shape == x.shape, "aligned amplitude")
    return np.column_stack((ready, np.where(ready, x, 0.)))


LIMIT = float(np.log(2.))


def _check(test, msg):
    if not test:
        raise ValueError(msg)


def _vector(z):
    z = np.ascontiguousarray(z, dtype=np.float64)
    _check(z.ndim == 1 and np.isfinite(z).all(), "finite vector")
    return z


def _matrix(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    _check(x.ndim == 2 and x.shape[1] in (2, 3, 4) and np.isfinite(x).all(), "expected two, three or four features")
    return x


def _parts(n):
    for i in range(0, n, 4096):
        yield slice(i, i + 4096)


def _objective(z, x, y, b, full=True):
    val = 5. * np.dot(b, b)
    if full:
        g = 10. * b
        h = np.eye(len(b)) * 10.
    for sl in _parts(len(x)):
        v = x[sl]
        eta = z[sl] + v @ b
        val += np.logaddexp(0., np.where(y[sl] > 0., -eta, eta)).sum()
        if full:
            p = np.exp(-np.logaddexp(0., -eta))
            g += v.T @ (p - y[sl])
            h += v.T @ (v * (p * (1. - p))[:, None])
    return (val, g, h) if full else val


def fit_offset(z, x, y):
    """No new intercept. The bound applies at scoring time only."""
    z, x, y = _vector(z), _matrix(x), _vector(y)
    _check(len(z) == len(x) == len(y) and np.isin(y, [0., 1.]).all()
           and 0 < y.sum() < len(y), "two aligned binary classes required")
    b = np.zeros(x.shape[1])
    for it in range(81):
        val, g, h = _objective(z, x, y, b)
        grad = float(np.max(np.abs(g)))
        _check(np.isfinite(val) and np.isfinite(grad), "nonfinite objective")
        if grad <= 1.e-7:
            return dict(coef=b, steps=it, gradient_inf=grad)
        if it == 80:
            break
        f = np.linalg.cholesky(h)
        step = np.linalg.solve(f.T, np.linalg.solve(f, g))
        descent = np.dot(g, step)
        slack = 64. * np.finfo(float).eps * max(1., abs(val))
        for j in range(33):
            rate = 2.**(-j)
            proposal = b - rate * step
            if _objective(z, x, y, proposal, False) <= val - 1.e-4 * rate * descent + slack:
                b = proposal
                break
        else:
            raise ArithmeticError("line search")
    raise ArithmeticError("iteration limit")


def shift(model, x):
    """Compute the raw linear contribution for all rows, in clock order."""
    x = _matrix(x)
    b = _vector(model["coef"])
    _check(b.shape == (x.shape[1],), "offset coefficients")
    out = np.empty(len(x))
    for sl in _parts(len(x)):
        out[sl] = x[sl] @ b
    _check(np.isfinite(out).all(), "nonfinite shift")
    return out


def adjust(z, d, bounded=True):
    """Return logits, without changing either input."""
    z, d = _vector(z), _vector(d)
    _check(z.shape == d.shape, "unaligned correction")
    result = z + (np.clip(d, -LIMIT, LIMIT) if bounded else d)
    _check(np.isfinite(result).all(), "nonfinite corrected logits")
    return result
