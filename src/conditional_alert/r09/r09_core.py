"""Strictly forward risk fusion and ridge-regularized logistic ranking with soft labels."""
import numpy as np

BLOCK = 4096


def require(ok, message):
    if not ok:
        raise ValueError(message)


def blocks(n):
    for start in range(0, n, BLOCK):
        yield slice(start, min(start + BLOCK, n))


def soft(lead, zero=0.25):
    """Use only the original first-passage label after selecting valid training keys."""
    a = np.asarray(lead)
    require(a.ndim == 1 and np.isin(a, [-1, 0, 1, 2, 3, 4, 99]).all(), "lead")
    require(zero in (0., .25, 1.), "zero-hour utility")
    return np.where((a == 1) | (a == 2), 1., np.where(a == 0, float(zero), 0.))


def design(a, q):
    """Call once per full, ordered UTC year before selecting eligible rows."""
    a, q = (np.asarray(u, dtype=np.float64) for u in (a, q))
    require(a.ndim == 1 and a.shape == q.shape and a.size > 0, "aligned scores")
    require(all(((0. <= u) & (u <= 1.)).all() for u in (a, q)), "score range")
    x, y = np.log1p(100. * a), np.log1p(100. * q)
    return np.column_stack((x, y, np.minimum(x, y), np.diff(x, prepend=x[0]),
                            np.diff(y, prepend=y[0])))


def checked(x):
    a = np.ascontiguousarray(x, dtype=np.float64)
    require(a.ndim == 2 and a.shape[1] > 0 and len(a) and np.isfinite(a).all(), "inputs")
    return a


def with_bias(x):
    b = np.empty((len(x), x.shape[1] + 1))
    b[:, 0], b[:, 1:] = 1., x
    return b


def solve(a, b):
    f = np.linalg.cholesky(a)
    return np.linalg.solve(f.T, np.linalg.solve(f, b))


def linear(model, X):
    x = checked(X)
    b = model["coef"]
    require(b.shape == (x.shape[1] + 1,) and np.isfinite(b).all(), "parameters")
    out = np.empty((len(x),) + b.shape[1:])
    for sl in blocks(len(x)):
        out[sl] = with_bias(x[sl]) @ b
    require(np.isfinite(out).all(), "linear predictor")
    return out


def expit(z):
    return np.exp(-np.logaddexp(0., -z))


def objective(x, y, w, coef, full=True):
    val = 5. * np.dot(coef[1:], coef[1:])
    if full:
        g = 10. * coef
        g[0] = 0.
        h = np.eye(len(coef)) * 10.
        h[0, 0] = 0.
    for sl in blocks(len(x)):
        v = with_bias(x[sl])
        z = v @ coef
        val += (w[sl] * (np.logaddexp(0., z) - y[sl] * z)).sum()
        if full:
            p = expit(z)
            g += v.T @ (w[sl] * (p - y[sl]))
            h += v.T @ (v * (w[sl] * p * (1. - p))[:, None])
    return (val, g, h) if full else val


def fit_logit(X, y, w=None):
    """Minimize the weighted sum of losses plus 5 times the squared slopes."""
    x = checked(X)
    y = np.ascontiguousarray(y, dtype=np.float64)
    w = np.ones(len(x)) if w is None else np.ascontiguousarray(w, dtype=np.float64)
    require(y.shape == w.shape == (len(x),) and ((0. <= y) & (y <= 1.)).all(), "targets")
    require(np.isfinite(w).all() and (w > 0.).all(), "positive task weights")
    require((y > 0.).any() and (y < 1.).any(), "positive and negative target mass")
    b = np.zeros(x.shape[1] + 1)
    for it in range(81):
        val, g, h = objective(x, y, w, b)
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
            if objective(x, y, w, proposal, False) <= val - 1.e-4 * rate * descent + slack:
                b = proposal
                break
        else:
            raise ArithmeticError("line search")
    raise ArithmeticError("iteration limit")


def predict_logit(model, X):
    return expit(linear(model, X))
