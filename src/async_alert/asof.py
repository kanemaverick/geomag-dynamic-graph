import numpy as np

# Fixed lags: (D, W, S).
_CFG = {
    "dst1": (1, 0, 0),
    "wind1": (0, 1, 0),
    "station1": (0, 0, 1),
    "chain1": (1, 1, 1),
    "dst2": (2, 0, 0),
    "live": (0, 0, 0),
}

def ages(k, case):
    """Return D, W, S lags for hourly indices k."""
    k = np.asarray(k, dtype=np.int64)
    if k.ndim != 1: raise ValueError("k must be one-dimensional")
    n = k.size
    if case in _CFG:
        d, w, s = _CFG[case]
        return tuple(np.full(n, x, dtype=np.int64) for x in (d, w, s))
    if case not in ("rotating", "outage"):
        raise ValueError("unknown case")
    D, W, S = np.zeros((3, n), dtype=np.int64)
    if n == 0: return D, W, S
    p = np.mod(k, 72)
    if case == "rotating":
        # D, W, S miss phases 0, 24, 48 for 3h each.
        D = np.where(p < 3, p + 1, 0)
        W = np.where((p >= 24) & (p < 27), p - 23, 0)
        S = np.where((p >= 48) & (p < 51), p - 47, 0)
    else:
        # All channels miss phases 12..14.
        v = np.where((p >= 12) & (p < 15), p - 11, 0)
        D, W, S = v.copy(), v.copy(), v.copy()
    return D, W, S

def first_update(index):
    """Flag first value and each later strict increase."""
    idx = np.asarray(index)
    if idx.ndim != 1: raise ValueError("index must be one-dimensional")
    if idx.size == 0: return np.zeros(0, dtype=bool)
    if np.any(idx[1:] < idx[:-1]):
        raise ValueError("index must be nondecreasing")
    out = np.ones(idx.shape, dtype=bool)
    out[1:] = idx[1:] > idx[:-1]
    return out

def self_check():
    """Check bounds, monotonic updates, duplicates, and 72h repetition."""
    for name, want in _CFG.items():
        got = ages([0, 1, 72], name)
        assert all(np.array_equal(a, np.full(3, v)) for a, v in zip(got, want))
    for name in ("rotating", "outage"):
        D, W, S = ages(np.arange(216), name)
        for a in (D, W, S):
            assert a.dtype.kind == "i" and a.shape == (216,)
            assert 0 <= a.min() and a.max() <= 3
            c = a.reshape(3, 72)
            assert np.array_equal(c[0], c[1]) and np.array_equal(c[1], c[2])
    assert all(a.shape == (0,) for a in ages([], "rotating"))
    k = np.array([0, 1, 2, 3, 24, 25, 26, 27, 48, 49, 50, 51])
    D, W, S = ages(k, "rotating")
    assert np.array_equal(D[:4], [1, 2, 3, 0])
    assert np.array_equal(W[4:8], [1, 2, 3, 0])
    assert np.array_equal(S[8:], [1, 2, 3, 0])
    D, W, S = ages(np.arange(11, 16), "outage")
    assert all(np.array_equal(a, [0, 1, 2, 3, 0]) for a in (D, W, S))
    assert first_update([]).shape == (0,) and first_update([]).dtype == bool
    assert np.array_equal(first_update([7]), [True])
    idx = np.array([0, 0, 1, 1, 2, 2, 3])
    fu = first_update(idx)
    assert fu.dtype == bool and np.array_equal(fu, [True, False, True, False, True, False, True])
    assert np.all(np.diff(idx) >= 0) and np.all(idx[fu][1:] > idx[fu][:-1])
    try:
        first_update([3, 2])
        raise AssertionError("reverse order must fail")
    except ValueError:
        pass
    return True
