"""Year-stratified histograms of one pooled model's intact residual paths."""
from dataclasses import dataclass

import numpy as np
from conditional_alert.r04.joint_path import EmpiricalPaths, early, probabilities

BETA = 8.0
_ROUND = 64 * np.finfo(np.float64).eps


def _check(ok, problem):
    if not ok:
        raise ValueError(problem)


def _sizes(sizes):
    n = np.asarray(sizes)
    _check(n.ndim == 1 and n.size and n.dtype.kind in "iu" and (n > 0).all()
           and sum(map(int, n)) <= 2**53, "need positive integer library sizes")
    return n.astype(np.int64, copy=False)


def conservative(rates, sizes):
    """Rows are issue times. Columns are years with fixed positive sample sizes."""
    n = _sizes(sizes)
    a = np.asarray(rates, dtype=np.float64)
    _check(a.ndim == 2 and a.shape[0] and a.shape[1] == len(n)
           and np.isfinite(a).all() and (a >= 0.).all() and (a <= 1.).all(),
           "invalid early rates")
    lo = a.min(axis=1)
    hi = a.max(axis=1)
    mean = (a * n).sum(axis=1) / n.sum()
    z = -BETA * (a - lo[:, None])
    # Small contrasts need expm1. For a large reduction, avoid 1 + (-1 + epsilon).
    delta = (np.expm1(z) * n).sum(axis=1) / n.sum()
    lg = np.empty_like(lo)
    small = delta >= -.5
    lg[small] = np.log1p(delta[small])
    lg[~small] = np.log((np.exp(z[~small]) * n).sum(axis=1) / n.sum())
    score = lo - lg / BETA
    _check(np.isfinite(score).all() and (score >= lo - _ROUND).all()
           and (score <= mean + _ROUND).all(), "outside risk bounds")
    # Only floating-point roundoff can reach these guards. Keep exact constants.
    return np.where(lo == hi, lo, np.maximum(lo, np.minimum(mean, score)))


def count_by_year(residual, origin_year, years, means):
    """Count all 16 crossing patterns for each issue time and origin year.

    The caller supplies the residual vectors from a single pooled fit, ordered
    chronologically. No fitting, column permutation or resampling occurs here.
    """
    r, y, yrs, mu = map(np.asarray, (residual, origin_year, years, means))
    _check(yrs.ndim == 1 and yrs.size and yrs.dtype.kind == "i"
           and np.all(np.diff(yrs.astype(np.int64)) == 1), "expected consecutive years")
    _check(y.ndim == 1 and y.size and y.dtype.kind == "i" and (y[1:] >= y[:-1]).all()
           and np.array_equal(np.unique(y), yrs), "missing or extra origin year")
    _check(r.shape == (len(y), 4) and r.dtype == np.float64 and np.isfinite(r).all(),
           "residual shape or value")
    _check(mu.ndim == 2 and mu.shape[1] == 4 and len(mu) and mu.dtype == np.float64
           and np.isfinite(mu).all(), "absolute means")
    sizes = np.diff(np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)])
    _check(sizes.max() <= np.iinfo(np.int32).max, "oversize year")
    counts = np.empty((len(mu), len(yrs), 16), dtype=np.int32)
    offset = 0
    for j, size in enumerate(sizes):
        counts[:, j, :] = EmpiricalPaths(r[offset:offset + size]).forecast(mu).pattern_counts
        offset += size
    _check(offset == len(r), "unclassified residuals")
    return counts, sizes


@dataclass(frozen=True)
class Mix:
    counts: np.ndarray
    joint: np.ndarray
    marginals: np.ndarray
    rates: np.ndarray
    mean: np.ndarray
    score: np.ndarray
    dispersion: np.ndarray


def pool(counts, sizes, reference):
    """Require agreement in every cell, before converting pooled counts to mass."""
    n = _sizes(sizes)
    c, ref = np.asarray(counts), np.asarray(reference)
    _check(c.ndim == 3 and c.shape[0] and c.shape[1:] == (len(n), 16)
           and c.dtype.kind in "iu" and c.min() >= 0 and c.max() <= n.max(),
           "invalid pattern counts")
    _check(ref.shape == (len(c), 16) and ref.dtype.kind in "iu"
           and ref.min() >= 0 and ref.max() <= n.sum(), "invalid reference")
    _check(np.all(c.sum(axis=2, dtype=np.int64) == n), "year support changed")
    full = c.sum(axis=1, dtype=np.int64)
    difference = np.argwhere(full != ref)
    if len(difference):
        t, j = difference[0]
        raise ValueError(f"pooled mismatch at row {t} pattern {j}: {full[t,j]} != {ref[t,j]}")
    joint, _, margins = probabilities(full)
    # First hit at +1 or +2 corresponds to bits 0100, 1000 or 1100 only.
    hits = c[:, :, [4, 8, 12]].sum(axis=2, dtype=np.int64)
    rates = hits / n
    mean = hits.sum(axis=1) / n.sum()
    _check(np.all(np.abs(early(joint) - mean) <= _ROUND), "first-passage identity")
    score = conservative(rates, n)
    _check(np.all(score <= mean + _ROUND), "integer-mean bound")
    score = np.minimum(score, mean)
    dispersion = np.sqrt(((rates - mean[:, None]) ** 2 * n).sum(axis=1) / n.sum())
    return Mix(full, joint, margins, rates, mean, score, dispersion)
