"""Ridge updates to four frozen forecasts using two observed covariates."""
import numpy as np

BLOCK = 4096
PENALTY = 10.
TOL = 1.e-10


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _values(a, width):
    x = np.ascontiguousarray(a, dtype=np.float64)
    _check(x.ndim == 2 and x.shape[1] == width and len(x) and np.isfinite(x).all(),
           "nonempty finite matrix with the specified width")
    return x


def _design(X):
    x = _values(X, 2)
    _check(np.isin(x[:, 0], [0., 1.]).all() and (x[:, 1] >= 0.).all() and
           (x[:, 1] <= 8.).all() and (x[x[:, 0] == 0., 1] == 0.).all(),
           "expected readiness and a masked scaled amplitude")
    return x


def _parts(n):
    for k in range(0, n, BLOCK):
        yield slice(k, k + BLOCK)


def fit_residual(X, residual):
    """Fit four independent slopes per input column, no intercept.

    X contains readiness and the scaled amplitude. The four response columns
    are observed minus frozen forecasts. Only eligible, complete training
    rows belong here. The loss is sum of squares plus 10 times squared norm.
    """
    x, y = _design(X), _values(residual, 4)
    _check(len(x) == len(y), "unaligned residuals")
    a = np.eye(2) * PENALTY
    b = np.zeros((2, 4))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for sl in _parts(len(x)):
            a += x[sl].T @ x[sl]
            b += x[sl].T @ y[sl]
        f = np.linalg.cholesky(a)
        beta = np.linalg.solve(f.T, np.linalg.solve(f, b))
        normal = a @ beta - b
        grad = PENALTY * beta
        for sl in _parts(len(x)):
            grad += x[sl].T @ (x[sl] @ beta - y[sl])
        # Check half-gradients independently for each horizon.
        scale = np.maximum(1., np.abs(b).max(axis=0))
        errors = np.maximum(np.abs(normal), np.abs(grad)).max(axis=0) / scale
    _check(np.isfinite(beta).all() and np.isfinite(errors).all() and errors.max() <= TOL,
           "ridge solve did not meet the normal-equation tolerance")
    return dict(coef=beta, steps=1, relative_error=errors,
                gradient_inf=float(np.abs(grad).max()))


def predict(model, X, baseline):
    """Add the unbounded correction. Preserve every unavailable row bitwise."""
    x = _design(X)
    base = _values(baseline, 4)
    coef = _values(model["coef"], 4)
    _check(len(x) == len(base) and coef.shape == (2, 4), "unaligned prediction inputs")
    out = base.copy()
    with np.errstate(over="raise", invalid="raise"):
        for sl in _parts(len(x)):
            use = x[sl, 0] == 1.
            out[sl][use] += x[sl][use] @ coef
    _check(np.isfinite(out).all(), "nonfinite updated forecast")
    return out


def net3(four):
    """End minus start for columns ordered by relative hours -1, 0, 1, 2."""
    y = _values(four, 4)
    with np.errstate(over="raise", invalid="raise"):
        return y[:, 3] - y[:, 0]
