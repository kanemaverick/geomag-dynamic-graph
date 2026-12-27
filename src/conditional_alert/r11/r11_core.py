"""Forward logistic fusion with soft labels and optional within-year ranking pairs."""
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


def design8(a, q, W):
    """Add two three-hour changes and an observed wind contrast, once per full year."""
    base = design(a, q)
    W = np.asarray(W, dtype=np.float64)
    require(W.ndim == 2 and W.shape[0] == len(base) and W.shape[1] >= 16, "aligned wind")
    require(np.isfinite(W[:, 14:16]).all(), "wind values")
    diff = np.zeros((len(base), 2))
    diff[3:] = base[3:, :2] - base[:-3, :2]
    signal = np.tanh((3. * W[:, 14] - W[:, 15]) / 10.)
    return np.column_stack((base, diff, signal))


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


def checked_pairs(pairs, n):
    """Indices address the concatenated training rows in the supplied order."""
    if pairs is None:
        return None
    require(len(pairs) == 3, "positive, negative, weight")
    pos, neg = (np.asarray(v) for v in pairs[:2])
    weight = np.asarray(pairs[2], dtype=np.float64)
    require(pos.ndim == 1 and pos.shape == neg.shape == weight.shape, "pair length")
    if len(pos) == 0:
        return None
    for v in (pos, neg):
        require(v.dtype.kind in "iu" and (v >= 0).all() and (v < n).all(), "pair index")
    require((pos != neg).all(), "self-pair")
    require(np.isfinite(weight).all() and (weight > 0.).all(), "pair weights")
    return pos, neg, weight


def objective(x, y, w, coef, full=True, pairs=None):
    """Sum the ordinary loss first, then the pair loss. Only slopes are penalized."""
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
    pair = checked_pairs(pairs, len(x))
    if pair is not None:
        pos, neg, weight = pair
        for sl in blocks(len(pos)):
            v = np.empty((len(pos[sl]), len(coef)))
            v[:, 0] = 0.
            v[:, 1:] = x[pos[sl]] - x[neg[sl]]
            z = v @ coef
            val += (weight[sl] * np.logaddexp(0., -z)).sum()
            if full:
                p = expit(z)
                g += v.T @ (weight[sl] * (p - 1.))
                h += v.T @ (v * (weight[sl] * p * (1. - p))[:, None])
    return (val, g, h) if full else val


def fit_logit(X, y, w=None, pairs=None):
    """Minimize row loss, optional ordered-pair loss and 5 times the squared slopes."""
    x = checked(X)
    y = np.ascontiguousarray(y, dtype=np.float64)
    w = np.ones(len(x)) if w is None else np.ascontiguousarray(w, dtype=np.float64)
    require(y.shape == w.shape == (len(x),) and ((0. <= y) & (y <= 1.)).all(), "targets")
    require(np.isfinite(w).all() and (w > 0.).all(), "positive task weights")
    require((y > 0.).any() and (y < 1.).any(), "positive and negative target mass")
    b = np.zeros(x.shape[1] + 1)
    for it in range(81):
        val, g, h = objective(x, y, w, b, pairs=pairs)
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
            if objective(x, y, w, proposal, False, pairs=pairs) <= val - 1.e-4 * rate * descent + slack:
                b = proposal
                break
        else:
            raise ArithmeticError("line search")
    raise ArithmeticError("iteration limit")


def predict_logit(model, X):
    return expit(linear(model, X))
