"""Matched early-warning opportunities with hour-level negative examples.

Input groups are integer keys for positive events and -1 for each negative
hour. Keys must be unique across calendars. Only fitting uses these keys.
"""
import numpy as np

BLOCK = 4096
MAX_STEPS = 160
MAX_HALVINGS = 40
GRAD_TOL = 1e-7
ARMIJO = 1e-4
RIDGE = 10.0


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _matrix(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    _check(x.ndim == 2 and min(x.shape) > 0 and np.isfinite(x).all(), "feature matrix")
    return x


def _groups(event_id, n):
    ids = np.asarray(event_id)
    _check(ids.shape == (n,) and ids.dtype.kind == "i" and (ids >= -1).all(),
           "signed integer event keys or -1")
    positive = ids >= 0
    _check(positive.any() and not positive.all(), "both classes required")
    rows = np.flatnonzero(positive)
    rows = rows[np.argsort(ids[rows], kind="stable")]
    _, starts, counts = np.unique(ids[rows], return_index=True, return_counts=True)
    _check(counts.max() <= 2, "more than two chances for an event")
    first = starts[counts == 2]
    return positive, rows[first], rows[first + 1]


def _sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def _blocks(n):
    for start in range(0, n, BLOCK):
        yield slice(start, min(start + BLOCK, n))


def _with_bias(x):
    b = np.empty((len(x), x.shape[1]+1), dtype=np.float64)
    b[:, 0], b[:, 1:] = 1., x
    return b


def _linear(x, coef):
    z = np.empty(len(x))
    for sl in _blocks(len(x)):
        z[sl] = _with_bias(x[sl]) @ coef
    _check(np.isfinite(z).all(), "nonfinite linear score")
    return z


def _components(z, groups, kind, derivatives):
    positive, i, j = groups
    signed = np.where(positive, -z, z)
    losses = np.logaddexp(0., signed)
    if derivatives:
        grad = np.where(positive, -_sigmoid(-z), _sigmoid(z))
        diag = _sigmoid(z) * _sigmoid(-z)
        off = np.zeros(len(i))
    if kind == "P":
        losses[i] *= .5
        losses[j] *= .5
        if derivatives:
            grad[i] *= .5
            grad[j] *= .5
            diag[i] *= .5
            diag[j] *= .5
    elif len(i):
        # The three terms represent just the first, just the second, or both
        # opportunities. Shift before exponentiation, including for large logits.
        a, b = z[i], z[j]
        ab = a + b
        m = np.maximum(np.maximum(a, b), ab)
        ra, rb, rc = np.exp(a-m), np.exp(b-m), np.exp(ab-m)
        den = ra + rb + rc
        u = m + np.log(den)
        losses[i] = np.logaddexp(0., -u)
        losses[j] = 0.
        if derivatives:
            ra, rb, rc = ra / den, rb / den, rc / den
            left, right = ra + rc, rb + rc
            q, p = _sigmoid(-u), _sigmoid(u)
            grad[i], grad[j] = -q * left, -q * right
            # The negative covariance term can make this Hessian indefinite.
            diag[i] = q * (p * left**2 - left * rb)
            diag[j] = q * (p * right**2 - right * ra)
            off = q * (p * left * right + ra * rb)
    value = float(losses.sum())
    if not derivatives:
        return value
    return value, grad, diag, off


def _objective(x, groups, coef, kind, derivatives=True):
    z = _linear(x, coef)
    penalty = .5 * RIDGE * np.dot(coef[1:], coef[1:])
    if not derivatives:
        return float(_components(z, groups, kind, False) + penalty)
    val, g, diag, off = _components(z, groups, kind, True)
    gradient = RIDGE * coef
    gradient[0] = 0.
    hessian = np.eye(len(coef)) * RIDGE
    hessian[0, 0] = 0.
    for sl in _blocks(len(x)):
        block = _with_bias(x[sl])
        gradient += block.T @ g[sl]
        hessian += block.T @ (block * diag[sl, None])
    if kind == "G":
        _, i, j = groups
        for sl in _blocks(len(i)):
            cross = _with_bias(x[i[sl]]).T @ (_with_bias(x[j[sl]]) * off[sl, None])
            hessian += cross + cross.T
    hessian = .5 * (hessian + hessian.T)
    value = float(val + penalty)
    _check(np.isfinite(value) and np.isfinite(gradient).all() and np.isfinite(hessian).all(),
           "nonfinite objective")
    return value, gradient, hessian


def objective(X, event_id, coef, kind):
    """Return value, gradient and exact Hessian. coef[0] is the intercept."""
    x = _matrix(X)
    b = np.asarray(coef, dtype=np.float64)
    _check(kind in ("P", "G") and b.shape == (x.shape[1]+1,) and np.isfinite(b).all(),
           "loss or coefficient vector")
    return _objective(x, _groups(event_id, len(x)), b, kind)


def _solve(x, groups, initial, kind):
    b = initial.copy()
    trace = []
    for step in range(MAX_STEPS+1):
        loss, grad, hess = _objective(x, groups, b, kind)
        norm = float(np.max(np.abs(grad)))
        if norm <= GRAD_TOL:
            return dict(coef=b, kind=kind, steps=step, gradient_inf=norm,
                        loss=loss, trace=trace)
        if step == MAX_STEPS:
            raise ArithmeticError(f"{kind}: iteration limit at gradient {norm}")
        low = float(np.linalg.eigvalsh(hess)[0])
        shift = 1. - low if low <= 1e-6 else 0.
        # Damping changes only the search direction. The original, unshifted
        # objective is used for every line search and stopping decision.
        if shift:
            hess.flat[::len(b)+1] += shift
        f = np.linalg.cholesky(hess)
        direction = np.linalg.solve(f.T, np.linalg.solve(f, grad))
        descent = float(np.dot(grad, direction))
        if not (np.isfinite(descent) and descent > 0.):
            raise ArithmeticError(f"{kind}: no descent")
        slack = 64. * np.finfo(float).eps * max(1., abs(loss))
        for j in range(MAX_HALVINGS+1):
            rate = 2.**(-j)
            proposal = b - rate * direction
            candidate = _objective(x, groups, proposal, kind, False)
            if np.isfinite(candidate) and candidate <= loss - ARMIJO * rate * descent + slack:
                trace.append(dict(loss=loss, next_loss=candidate, gradient_inf=norm,
                                  minimum_eigenvalue=low, shift=shift, halvings=j, descent=descent))
                b = proposal
                break
        else:
            raise ArithmeticError(f"{kind}: line search at gradient {norm}")


def fit_pair(X, event_id):
    """Fit P from zero and G from the converged P for the same feature matrix."""
    x = _matrix(X)
    groups = _groups(event_id, len(x))
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        p = _solve(x, groups, np.zeros(x.shape[1]+1), "P")
        g = _solve(x, groups, p["coef"], "G")
    return {"P": p, "G": g}


def predict(model, X):
    """Positive, monotone hourly ranking score. No event grouping at inference."""
    x = _matrix(X)
    coef = np.asarray(model["coef"], dtype=np.float64)
    _check(coef.shape == (x.shape[1]+1,) and np.isfinite(coef).all(), "coefficient vector")
    return _sigmoid(_linear(x, coef))
