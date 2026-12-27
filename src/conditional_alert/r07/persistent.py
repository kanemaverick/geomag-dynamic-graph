"""Same-station sign persistence over two adjacent observed hours.

Each input row is one UTC hour. Columns follow the fixed station inventory.
No origin outside the supplied calendar is consulted. All outputs are raw:
fit the transform on training rows only before appending to a base design.
"""
import numpy as np


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _counts(a, b, good):
    """Integer counts. Cyclic +1 shifts the later signs over the intersection."""
    m = good.shape[1]
    aa = (a < 0) & good
    bb = (b < 0) & good
    # At column j the donor is the preceding surviving station, with wrap
    # inside this row and this band only. Invalid donors are never consumed.
    prefix = np.maximum.accumulate(np.where(good, np.arange(m), -1), axis=1)
    donor = np.roll(prefix, 1, axis=1)
    donor = np.where(donor < 0, prefix[:, -1:], donor)
    shifted = np.take_along_axis(bb, np.maximum(donor, 0), axis=1) & good
    counts = [v.sum(1) for v in (good, aa, bb, shifted, aa & bb, aa & shifted)]
    _check(np.array_equal(counts[2], counts[3]), "permutation changed a marginal")
    return counts


def persistence(t, delta, mlat, main):
    """Return a raw 12-column block, two three-column contrasts and count evidence.

    t is the integer issue hour in the same year as delta. For each absolute
    magnetic-latitude band the four shared columns are coverage, previous
    negative rate, current negative rate and their product, in that order.
    previous and current refer to t-2 and t-1. Missingness is evaluated first.
    """
    t = np.asarray(t)
    d = np.asarray(delta, dtype=np.float64)
    lat = np.asarray(mlat, dtype=np.float64)
    sel = np.asarray(main)
    _check(d.ndim == 2 and sel.shape == lat.shape == (d.shape[1],) and sel.dtype == bool,
           "station axes")
    _check(np.isfinite(lat).all() and (abs(lat) <= 90).all(), "magnetic latitude")
    _check(t.ndim == 1 and t.dtype.kind in "iu" and t.size > 0 and
           t.min() >= 2 and t.max() <= len(d) and (np.diff(t.astype(np.int64)) > 0).all(),
           "same-year ordered hours")
    h = t.astype(np.int64) - 1
    band = np.searchsorted([40., 60.], np.abs(lat), side="right")
    names = ("intersection", "prev_neg", "curr_neg", "shift_neg", "same_neg", "cyclic_neg")
    audit = {key: np.zeros((len(t), 3), dtype=np.int64) for key in names}
    sizes = np.zeros(3, dtype=np.int64)
    for k in range(3):
        ii = np.flatnonzero(sel & (band == k))
        sizes[k] = len(ii)
        if not len(ii):
            continue
        for start in range(0, len(t), 1024):
            sl = slice(start, start + 1024)
            end = h[sl, None]
            a, b = d[end - 1, ii], d[end, ii]
            good = np.isfinite(a) & np.isfinite(b)
            for key, counts in zip(names, _counts(a, b, good)):
                audit[key][sl, k] = counts
    n = audit["intersection"]
    den = np.where(n >= 2, n, np.nan)
    a = audit["prev_neg"] / den
    b = audit["curr_neg"] / den
    ab = a * b
    shared = np.stack((n / np.maximum(sizes, 1), a, b, ab), axis=2)
    same = audit["same_neg"] / den - ab
    shifted = audit["cyclic_neg"] / den - ab
    audit["band_n"] = sizes
    return (np.ascontiguousarray(shared.reshape(len(t), 12)),
            np.ascontiguousarray(same), np.ascontiguousarray(shifted), audit)


def raw_persistence(shared, same, shifted, view):
    """Unobserved or inactive contrasts stay missing until scaling."""
    common = np.asarray(shared, dtype=np.float64)
    _check(view in ("M", "T", "P") and common.ndim == 2 and common.shape[1] == 12,
           "persistence view")
    _check(np.shape(same) == np.shape(shifted) == (len(common), 3), "contrast axes")
    last = same if view == "T" else shifted if view == "P" else np.full((len(common), 3), np.nan)
    return np.ascontiguousarray(np.column_stack((common, last)), dtype=np.float64)


def extend(base, raw, scale, view):
    """Append the standardized block to an unchanged 64-column base design."""
    base, raw = np.asarray(base), np.asarray(raw)
    _check(view in ("M", "T", "P") and base.shape == (len(base), 64) and
           raw.shape == (len(base), 15) and np.isfinite(base).all() and not np.isinf(raw).any(),
           "design")
    fill, center, std, locked = [np.asarray(scale[k]) for k in ("fill", "center", "std", "locked")]
    _check(all(x.shape == (15,) for x in (fill, center, std, locked)) and locked.dtype == bool
           and np.all(std[~locked] >= 1.e-8), "scale")
    z = (np.where(np.isfinite(raw), raw, fill) - center) / np.where(locked, 1., std)
    z[:, locked] = 0.
    if view == "M":
        z[:, -3:] = 0.
    _check(np.isfinite(z).all(), "non-finite standardized feature")
    out = np.empty((len(base), 79), dtype=np.float64)
    out[:, :64] = base
    np.clip(z, -8., 8., out=out[:, 64:])
    return out


def _matrix(x):
    a = np.ascontiguousarray(x, dtype=np.float64)
    _check(a.ndim == 2 and a.shape[0] and a.shape[1] in (64, 79) and
           np.isfinite(a).all(), "finite design")
    return a


def _batches(x):
    for start in range(0, len(x), 4096):
        sl = slice(start, min(start + 4096, len(x)))
        v = np.empty((len(x[sl]), x.shape[1] + 1))
        v[:, 0], v[:, 1:] = 1., x[sl]
        yield sl, v


def _expit(z):
    return np.exp(-np.logaddexp(0., -z))


def _objective(x, y, coef, full=True):
    val = 5. * np.dot(coef[1:], coef[1:])
    if full:
        g = 10. * coef
        g[0] = 0.
        h = np.eye(len(coef)) * 10.
        h[0, 0] = 0.
    for sl, v in _batches(x):
        z = v @ coef
        val += np.logaddexp(0., np.where(y[sl] > 0., -z, z)).sum()
        if full:
            p = _expit(z)
            g += v.T @ (p - y[sl])
            h += v.T @ (v * (p * (1. - p))[:, None])
    return (val, g, h) if full else val


def fit_logit(x, y):
    """Fit the same penalized binary log loss at either input width."""
    x = _matrix(x)
    y = np.ascontiguousarray(y, dtype=np.float64)
    _check(y.shape == (len(x),) and np.isin(y, [0., 1.]).all() and
           0 < y.sum() < len(y), "two binary classes required")
    b = np.zeros(x.shape[1] + 1)
    for it in range(81):
        val, g, h = _objective(x, y, b)
        grad = float(np.max(np.abs(g)))
        _check(np.isfinite(val) and np.isfinite(grad) and np.isfinite(h).all(), "objective")
        if grad <= 1.e-7:
            return dict(coef=b, steps=it, gradient_inf=grad)
        if it == 80:
            break
        factor = np.linalg.cholesky(h)
        step = np.linalg.solve(factor.T, np.linalg.solve(factor, g))
        descent = np.dot(g, step)
        slack = 64. * np.finfo(float).eps * max(1., abs(val))
        for j in range(33):
            rate = 2.**(-j)
            proposal = b - rate * step
            if _objective(x, y, proposal, False) <= val - 1.e-4 * rate * descent + slack:
                b = proposal
                break
        else:
            raise ArithmeticError("line search")
    raise ArithmeticError("iteration limit")


def score(model, x):
    """Finite monotone score from a fitted linear predictor."""
    x = _matrix(x)
    b = np.asarray(model["coef"], dtype=np.float64)
    _check(b.shape == (x.shape[1] + 1,) and np.isfinite(b).all(), "parameter axes")
    z = np.empty(len(x))
    for sl, v in _batches(x):
        z[sl] = v @ b
    _check(np.isfinite(z).all(), "linear predictor")
    return _expit(z)
