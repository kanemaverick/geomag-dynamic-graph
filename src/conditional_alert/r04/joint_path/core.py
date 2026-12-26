"""A multi-output ridge fit with paired empirical first-passage distributions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALPHA = 0.02
TOL = 1e-10
FIT_BATCH = 4096
QUERY_BATCH = 128
STRIDE = 256
LIMIT = -50.0
STATES = (-1, 0, 1, 2, None)
# The least significant bit is the earliest horizon.
_HIT = (np.arange(16)[:, None] >> np.arange(4)) & 1
_FIRST = np.eye(5, dtype=np.int64)[np.where(_HIT.any(1), _HIT.argmax(1), 4)]
_BITS = np.array([1 << i for i in range(8)], dtype=np.uint8)


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _finite(a, shape, label):
    _require(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all(), label)


def training_paths(t, eligible, complete, d, z, n_hours):
    """Align the four historical targets on one complete, unfiltered year clock.

    d is Dst[t-2]. z is the historical label Dst[t-1]. Trajectories are
    gathered on the original clock before restricting origin rows.
    """
    t, eligible, complete, d, z = map(np.asarray, (t, eligible, complete, d, z))
    _require(n_hours >= 67 and t.dtype.kind == "i" and
             np.array_equal(t, np.arange(61, n_hours - 2)), "year clock")
    _require(eligible.dtype == complete.dtype == np.bool_ and eligible.shape == t.shape
             and np.array_equal(complete, t + 4 < n_hours), "eligibility/follow-up")
    _finite(d, t.shape, "visible base")
    _finite(z, t.shape, "training labels")
    _require(np.array_equal(z[:-1], d[1:]), "label and visible base misaligned")
    use = eligible & complete & (t <= n_hours - 6)
    idx = np.flatnonzero(use)
    pos = idx[:, None] + np.arange(4)
    _require(np.array_equal(t[pos], t[idx, None] + np.arange(4)), "nonconsecutive labels")
    y = z[pos] - d[idx, None]
    _finite(y, (len(idx), 4), "non-finite response")
    return idx, y


@dataclass(frozen=True)
class Fit:
    coef: np.ndarray
    intercept: np.ndarray
    residual: np.ndarray
    relative_error: float
    intercept_error: float
    objective: float

    def absolute_mean(self, x, d):
        """The only online inputs are visible features and the visible Dst base."""
        x, d = np.asarray(x), np.asarray(d)
        _finite(x, (len(x), len(self.coef)), "prediction features")
        _finite(d, (len(x),), "visible base")
        mu = d[:, None] + (x @ self.coef + self.intercept)
        _finite(mu, (len(x), 4), "absolute forecast")
        return mu


def fit(x, y):
    """Minimize SSE / (2 n) + ALPHA / 2 times squared slopes, with a free intercept."""
    x, y = np.asarray(x), np.asarray(y)
    _require(x.ndim == 2 and min(x.shape) > 0, "empty fit")
    n, width = x.shape
    _finite(x, (n, width), "training features")
    _finite(y, (n, 4), "training responses")
    mx, my = x.mean(axis=0), y.mean(axis=0)
    gram = np.zeros((width, width))
    rhs = np.zeros((width, 4))
    for start in range(0, n, FIT_BATCH):
        sl = slice(start, start + FIT_BATCH)
        xc = x[sl] - mx
        gram += xc.T @ xc
        rhs += xc.T @ (y[sl] - my)
    gram /= n
    rhs /= n
    gram.flat[::width + 1] += ALPHA
    lower = np.linalg.cholesky(gram)
    coef = np.linalg.solve(lower.T, np.linalg.solve(lower, rhs))
    intercept = my - mx @ coef
    residual = y - (x @ coef + intercept)
    _finite(coef, (width, 4), "ridge slopes")
    _finite(residual, (n, 4), "ridge residuals")
    error = float(np.max(np.abs(gram @ coef - rhs)) / max(1., np.abs(rhs).max()))
    free_error = float(np.abs(residual.mean(0)).max() / max(1., np.abs(my).max()))
    obj = float(np.sum(residual ** 2) / (2 * n) + ALPHA * np.sum(coef ** 2) / 2)
    _require(np.isfinite(obj) and error <= TOL and free_error <= TOL, "ridge normal equations")
    return Fit(coef, intercept, residual, error, free_error, obj)


def audit(mass):
    """Check all disjoint classes, including no crossing."""
    a = np.asarray(mass)
    _require(a.ndim == 2 and len(a) and a.shape[1] == 5, "five masses required")
    _finite(a, (len(a), 5), "non-finite masses")
    error = np.abs(a.sum(axis=1) - 1.)
    bad = np.flatnonzero((a.min(1) < 0.) | (a.max(1) > 1.) | (error > TOL))
    if len(bad):
        raise ValueError(f"invalid mass at row {bad[0]}")
    return float(error.max())


def probabilities(counts):
    """Compute both laws from the same histogram of four-bit crossing patterns."""
    counts = np.asarray(counts)
    _require(counts.ndim == 2 and counts.shape[1] == 16 and len(counts) > 0 and
             counts.dtype.kind == "i" and counts.min() >= 0, "pattern counts")
    n = counts.sum(axis=1, keepdims=True)
    _require(n[0, 0] > 0 and np.all(n == n[0, 0]), "path count changed")
    marginal_counts = counts @ _HIT
    marginal = marginal_counts / n
    joint = (counts @ _FIRST) / n
    survival = np.cumprod(1. - marginal, axis=1)
    independent = np.empty_like(joint)
    independent[:, 0] = marginal[:, 0]
    independent[:, 1:4] = survival[:, :3] * marginal[:, 1:]
    independent[:, 4] = survival[:, -1]
    audit(joint)
    audit(independent)
    _require(np.array_equal(joint[:, 0], independent[:, 0]), "first marginal changed")
    return joint, independent, marginal_counts


def early(mass):
    """Probability of a first crossing one or two full hours ahead."""
    audit(mass)
    e = mass[:, 2] + mass[:, 3]
    _require((e >= 0.).all() and (e <= 1.).all(), "early probability")
    return e


class _Column:
    """Index sorted residuals while retaining original path membership as bits."""

    def __init__(self, values, stride):
        self.order = np.argsort(values, kind="stable")
        self.values = values[self.order]
        self.stride = stride
        n = len(values)
        blocks = n // stride
        self.prefix = np.zeros((blocks + 1, (n + 7) // 8), dtype=np.uint8)
        ids = self.order[:blocks * stride]
        block = 1 + np.arange(len(ids)) // stride
        np.bitwise_or.at(self.prefix, (block, ids // 8), _BITS[ids % 8])
        np.bitwise_or.accumulate(self.prefix, axis=0, out=self.prefix)

    def hits(self, mu):
        # Search using the reconstructed absolute Dst. Moving mu to the
        # other side of the inequality can change a floating-point tie.
        low = np.zeros(len(mu), dtype=np.int64)
        high = np.full(len(mu), len(self.values), dtype=np.int64)
        while np.any(low < high):
            mid = (low + high) // 2
            val = self.values[np.minimum(mid, len(self.values) - 1)]
            cross = mu + val <= LIMIT
            active = low < high
            low = np.where(active & cross, mid + 1, low)
            high = np.where(active & ~cross, mid, high)
        block, tail = np.divmod(low, self.stride)
        packed = self.prefix[block]
        # Complete just the part after the preceding full block.
        r, offset = np.nonzero(np.arange(self.stride) < tail[:, None])
        ids = self.order[block[r] * self.stride + offset]
        np.bitwise_or.at(packed, (r, ids // 8), _BITS[ids % 8])
        return low, [int.from_bytes(row, "little") for row in packed]


def _patterns(full, masks):
    # Split each group by the next crossing bit. There are exactly 16
    # groups at the end and every historical path belongs to one group.
    cells = [full]
    for mask in masks:
        hit = [c & mask for c in cells]
        cells = [c ^ h for c, h in zip(cells, hit)] + hit
    return [c.bit_count() for c in cells]


@dataclass(frozen=True)
class Forecast:
    pattern_counts: np.ndarray
    marginal_counts: np.ndarray
    joint: np.ndarray
    independent: np.ndarray


class EmpiricalPaths:
    """Full equally weighted residual library. No resampling or future inputs."""

    def __init__(self, residual, *, stride=STRIDE):
        residual = np.asarray(residual)
        _require(len(residual) > 0 and isinstance(stride, int) and stride > 0, "path library")
        _finite(residual, (len(residual), 4), "four residual columns required")
        self.n = len(residual)
        self.columns = tuple(_Column(col, stride) for col in residual.T)

    def forecast(self, means, *, batch=QUERY_BATCH):
        """Count paths in time blocks. The empirical sample is identical in each block."""
        means = np.asarray(means)
        _require(len(means) and isinstance(batch, int) and batch > 0, "empty forecast")
        _finite(means, (len(means), 4), "four absolute means required")
        counts = np.empty((len(means), 16), dtype=np.int64)
        reference = np.empty((len(means), 4), dtype=np.int64)
        full = (1 << self.n) - 1
        with np.errstate(over="raise", invalid="raise"):
            for start in range(0, len(means), batch):
                sl = slice(start, start + batch)
                masks = []
                for j, column in enumerate(self.columns):
                    reference[sl, j], hit = column.hits(means[sl, j])
                    masks.append(hit)
                counts[sl] = [_patterns(full, row) for row in zip(*masks, strict=True)]
        joint, independent, marginal_counts = probabilities(counts)
        _require(np.all(counts.sum(1) == self.n), "incomplete path partition")
        _require(np.array_equal(marginal_counts, reference), "different empirical marginals")
        return Forecast(counts, marginal_counts, joint, independent)
