"""Lookahead labels from first-crossing event hours."""
import numpy as np


def _check(a, name, end):
    a = np.asarray(a)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if a.size == 0:
        return a.astype(np.int64)
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must be integer")
    if np.any(a < 0) or np.any(a > end):
        raise ValueError(f"{name} out of range")
    if a.size > 1 and np.any(a[1:] <= a[:-1]):
        raise ValueError(f"{name} must be strictly increasing")
    return a.astype(np.int64, copy=False)


def classify(events, issue, end):
    if isinstance(end, (bool, np.bool_)) or not isinstance(end, (int, np.integer)):
        raise ValueError("end must be an integer")
    if end < 0:
        raise ValueError("end must be nonnegative")
    end = int(end)
    ev = _check(events, "events", end)
    iss = _check(issue, "issue", end)
    idx = np.searchsorted(ev, iss, side="left")
    has = idx < ev.size
    d = np.full(iss.shape, 24, dtype=np.int64)
    d[has] = ev[idx[has]] - iss[has]
    out = np.where(d <= 2, d, np.where(d <= 5, 3, np.where(d <= 23, 4, 5)))
    out = out.astype(np.int64)
    out[iss > end - 23] = -1
    return out


def self_check():
    a = np.array
    # Exact event at issue and nearby boundaries.
    np.testing.assert_array_equal(classify(a([10]), a([10]), 100), [0])
    np.testing.assert_array_equal(classify(a([10]), a([4, 5, 7, 8, 9]), 100), [4, 3, 3, 2, 1])
    np.testing.assert_array_equal(classify(a([23]), a([0]), 100), [4])
    np.testing.assert_array_equal(classify(a([24]), a([0]), 100), [5])
    # Previous event already passed.
    np.testing.assert_array_equal(classify(a([5, 10]), a([6, 7]), 100), [3, 3])
    # Exact horizon end is legal; later issues are truncated.
    np.testing.assert_array_equal(classify(a([100]), a([77]), 100), [4])
    np.testing.assert_array_equal(classify(a([78]), a([78]), 100), [-1])
    # Empty events and final-year truncation.
    np.testing.assert_array_equal(classify(a([], dtype=int), a([0, 5]), 100), [5, 5])
    np.testing.assert_array_equal(classify(a([99]), a([99]), 100), [-1])
    return True
