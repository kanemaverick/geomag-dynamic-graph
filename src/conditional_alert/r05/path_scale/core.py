"""Conditional error scales for intact four-step first-passage trajectories."""
from dataclasses import dataclass

import numpy as np
from conditional_alert.r04.joint_path import EmpiricalPaths, Forecast, LIMIT, probabilities
from conditional_alert.r04.joint_path.core import _patterns

PENALTY = 0.1
LOG_BOUND = np.log(2.0)
TOLERANCE = 1e-10
QUERY_BATCH = 64
STRIDE = 256


def require(ok, label):
    if not ok:
        raise ValueError(label)


def matrix(x, width, n=None):
    a = np.asarray(x)
    require(a.ndim == 2 and a.shape[1] == width and len(a) > 0 and
            (n is None or len(a) == n) and a.dtype == np.float64 and
            np.isfinite(a).all(), "finite float64 rows required")
    return a


def bounded_scale(centered):
    z = matrix(centered, 4)
    return np.exp(np.clip(z, -LOG_BOUND, LOG_BOUND))


def scales(s, n):
    s = matrix(s, 4, n)
    require(s.min() >= 0.5 and s.max() <= 2., "scale outside [0.5, 2]")
    return s


@dataclass(frozen=True)
class ScaleFit:
    coef: np.ndarray
    intercept: np.ndarray
    center: np.ndarray
    error: float
    intercept_error: float
    objective: np.ndarray

    def centered(self, u):
        return matrix(matrix(u, 3) @ self.coef + self.intercept - self.center, 4)

    def predict(self, u):
        return bounded_scale(self.centered(u))


def fit_scale(u, residual):
    """Use only the original trajectory rows and their paired in-sample errors."""
    u = matrix(u, 3)
    r = matrix(residual, 4, len(u))
    with np.errstate(over="raise", invalid="raise"):
        n = len(u)
        y = np.log1p(np.abs(r))
        mx, my = u.mean(0), y.mean(0)
        x = u - mx
        a = x.T @ x / n + PENALTY * np.eye(3)
        b = x.T @ (y - my) / n
        lower = np.linalg.cholesky(a)
        coef = np.linalg.solve(lower.T, np.linalg.solve(lower, b))
        intercept = my - mx @ coef
        prediction = u @ coef + intercept
        center = prediction.mean(0)
        err = prediction - y
        grad = float(np.abs(a @ coef - b).max() / max(1., np.abs(b).max()))
        free = float(np.abs(err.mean(0)).max() / max(1., np.abs(my).max()))
        obj = (np.mean(err * err, axis=0) + PENALTY * (coef * coef).sum(0)) / 2
    require(max(grad, free) <= TOLERANCE and np.isfinite(obj).all(), "scale normal equations")
    return ScaleFit(coef, intercept, center, grad, free, obj)


def standardize(residual, s_fit):
    """Keep row membership and column order, including a possible nonzero mean."""
    r = matrix(residual, 4)
    with np.errstate(over="raise", invalid="raise"):
        return matrix(r / scales(s_fit, len(r)), 4)


def _hits(column, mean, scale):
    # Positive scales keep the order of the stored residuals. Binary search
    # directly on the forecast, with two distinct binary64 operations.
    lo = np.zeros(len(mean), dtype=np.int64)
    hi = np.full_like(lo, len(column.values))
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        value = column.values[np.minimum(mid, len(column.values) - 1)]
        hit = mean + value * scale <= LIMIT
        active = lo < hi
        lo = np.where(active & hit, mid + 1, lo)
        hi = np.where(active & ~hit, mid, hi)
    block, tail = np.divmod(lo, column.stride)
    packed = column.prefix[block]
    row, col = np.nonzero(np.arange(column.stride) < tail[:, None])
    ids = column.order[block[row] * column.stride + col]
    np.bitwise_or.at(packed, (row, ids // 8), (1 << (ids % 8)).astype(np.uint8))
    return lo, [int.from_bytes(bits, "little") for bits in packed]


class ScaledPaths:
    """Full paired paths. A query supplies means and scales only from visible data."""

    def __init__(self, residual, s_fit, *, stride=STRIDE):
        z = standardize(residual, s_fit)
        self.n = len(z)
        self.mean_raw = np.asarray(residual).mean(0)
        self.mean_standardized = z.mean(0)
        self.bank = EmpiricalPaths(z, stride=stride)

    def mean_shift(self, s_now):
        """Distribution mean minus the fixed regression mean at each horizon."""
        return scales(s_now, len(s_now)) * self.mean_standardized

    def forecast(self, means, s_now, *, batch=QUERY_BATCH):
        mu = matrix(means, 4)
        scale = scales(s_now, len(mu))
        require(isinstance(batch, int) and batch > 0, "positive query batch")
        counts = np.empty((len(mu), 16), dtype=np.int64)
        marginal = np.empty((len(mu), 4), dtype=np.int64)
        full = (1 << self.n) - 1
        with np.errstate(over="raise", invalid="raise"):
            for start in range(0, len(mu), batch):
                sl = slice(start, start + batch)
                masks = []
                for j, column in enumerate(self.bank.columns):
                    marginal[sl, j], mask = _hits(column, mu[sl, j], scale[sl, j])
                    masks.append(mask)
                counts[sl] = [_patterns(full, pat) for pat in zip(*masks, strict=True)]
        joint, independent, marginal_check = probabilities(counts)
        require((counts.sum(1) == self.n).all() and np.array_equal(marginal, marginal_check),
                "incomplete partition or inconsistent marginal")
        return Forecast(counts, marginal, joint, independent)


def direct_counts(residual, s_fit, means, s_now):
    """Small-query oracle. Evaluate the absolute threshold on every original path."""
    z = standardize(residual, s_fit)
    mu = matrix(means, 4)
    now = scales(s_now, len(mu))
    out = np.empty((len(mu), 16), dtype=np.int64)
    with np.errstate(over="raise", invalid="raise"):
        for i, (m, s) in enumerate(zip(mu, now, strict=True)):
            bits = (m + z * s <= -50.0).astype(np.int32)
            out[i] = np.bincount(bits @ np.array([1, 2, 4, 8], dtype=np.int32), minlength=16)
    return out
