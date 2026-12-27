"""Empirical residual bands for imputed Dst; no time-series coverage guarantee."""
import numpy as np


def _ok_age(a):
    return bool(np.all(np.isfinite(a) & np.isin(a, (1.0, 2.0, 3.0))))


def _width(err, mask):
    e = np.abs(err[mask])
    n = e.size
    k = min(n, (9 * n + 18) // 10)  # ceil(0.9*(n+1)), capped at n
    return float(np.partition(e, k - 1)[k - 1]), n


def bands(err, old_age, old_level, age, level):
    """Return lower, upper, and historical count for each new sample."""
    err = np.asarray(err, dtype=float)
    old_age = np.asarray(old_age, dtype=float)
    old_level = np.asarray(old_level, dtype=float)
    age = np.asarray(age, dtype=float)
    level = np.asarray(level, dtype=float)
    if err.ndim != 1 or old_age.ndim != 1 or old_level.ndim != 1:
        raise ValueError("historical inputs must be 1-D")
    if err.size == 0 or not (err.size == old_age.size == old_level.size):
        raise ValueError("history must be nonempty and aligned")
    if not (_ok_age(old_age) and np.all(np.isfinite(err)) and np.all(np.isfinite(old_level))):
        raise ValueError("invalid historical values")
    age, level = np.broadcast_arrays(age, level)
    if not (_ok_age(age) and np.all(np.isfinite(level))):
        raise ValueError("invalid new-sample values")
    lower = np.empty(age.shape)
    upper = np.empty(age.shape)
    count = np.empty(age.shape, dtype=int)
    old_bucket = old_level <= -30.0
    for a in np.unique(age):
        same_age = old_age == a
        for low in (False, True):
            target = (age == a) & ((level <= -30) == low)
            if not target.any():
                continue
            use = same_age & (old_bucket == low)
            if use.sum() < 40:
                use = same_age if same_age.sum() >= 40 else np.ones(err.size, bool)
            w, n = _width(err, use)
            lower[target] = level[target]-w
            upper[target] = level[target]+w
            count[target] = n
    return lower, upper, count


def self_check():
    """Check fallback boundaries and absence of future information."""
    err = np.arange(1.0, 169.0)
    old_age = np.r_[np.ones(79), np.full(39, 2.0), np.full(50, 3.0)]
    old_level = np.r_[np.full(40, -40.0), np.full(39, -10.0),
                      np.full(20, -40.0), np.full(19, -10.0), np.full(50, -40.0)]
    age = np.array([1.0, 1.0, 2.0])
    level = np.array([-40.0, -10.0, -30.0])
    lo, hi, n = bands(err, old_age, old_level, age, level)
    assert n.tolist() == [40, 79, 168]
    assert np.allclose(lo, [-77.0, -82.0, -183.0])
    assert np.allclose(hi, [-3.0, 62.0, 123.0])
    lo1, hi1, n1 = bands(err, old_age, old_level, age[:1], level[:1])
    assert n1[0] == 40 and lo1[0] == lo[0] and hi1[0] == hi[0]
    for bad in (np.array([0.0]), np.array([4.0]), np.array([1.5]), np.array([np.nan])):
        try:
            bands(np.zeros(1), bad, np.array([-10.0]), 1.0, -10.0)
        except ValueError:
            pass
        else:
            raise AssertionError("bad age accepted")
    try:
        bands([], [], [], 1.0, -10.0)
    except ValueError:
        pass
    else:
        raise AssertionError("empty history accepted")
    return True
