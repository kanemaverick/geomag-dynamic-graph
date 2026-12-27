"""Fit a nine-feature logistic correction around fixed linear predictions."""
import numpy as np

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
    _check(x.ndim == 2 and x.shape[1] == 9 and np.isfinite(x).all(), "expected nine features")
    return x


def _parts(n):
    for i in range(0, n, 4096):
        yield slice(i, i + 4096)


def _objective(z, x, y, b, full=True):
    val = 5. * np.dot(b, b)
    if full:
        g = 10. * b
        h = np.eye(9) * 10.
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
    b = np.zeros(9)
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
    _check(b.shape == (9,), "offset coefficients")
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
