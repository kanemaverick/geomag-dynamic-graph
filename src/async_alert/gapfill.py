import numpy as np


def _prepare(history, age, mode, change):
    if mode not in ("hold", "trend", "learned"):
        raise ValueError("unknown mode")
    try:
        hist = np.asarray(history, dtype=float)
        ages = np.asarray(age, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid array input") from exc
    if hist.ndim != 2 or hist.shape[1] != 24:
        raise ValueError("history must have shape (n, 24)")
    if not np.all(np.isfinite(hist)):
        raise ValueError("history must be finite")
    if ages.ndim != 1 or ages.shape[0] != hist.shape[0]:
        raise ValueError("age must have shape (n,)")
    if not np.all(np.isfinite(ages)):
        raise ValueError("age must be finite")
    if np.any((ages < 0) | (ages > 3) | (ages != np.floor(ages))):
        raise ValueError("age must be an integer in 0..3")
    ages = ages.astype(np.int64)

    chg = None
    if mode == "learned":
        if change is None:
            raise ValueError("change is required for learned mode")
        try:
            chg = np.asarray(change, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid change input") from exc
        if chg.ndim != 1 or chg.shape[0] != hist.shape[0]:
            raise ValueError("change must have shape (n,)")
        if not np.all(np.isfinite(chg)):
            raise ValueError("change must be finite")
    return hist, ages, chg


def fill(history, age, mode, change=None):
    """Shift visible history and fill recent missing hours."""
    hist, ages, chg = _prepare(history, age, mode, change)
    step = ages[:, None]-np.arange(24)
    out = np.take_along_axis(hist, np.maximum(-step, 0), axis=1)
    if mode == "trend":
        slope = np.clip((hist[:, 0]-hist[:, 3])/3., -10., 10.)
    elif mode == "learned":
        slope = np.clip(chg/np.maximum(ages, 1), -30., 30.)
    else:
        return out
    return out + np.maximum(step, 0)*slope[:, None]


def self_check():
    """Check mixed ages on 70 synthetic rows."""
    n = 70
    t = np.arange(24, dtype=float)
    rows = np.arange(n, dtype=float)[:, None]
    hist = 12.0 * np.sin(0.25 * t[None, :] + 0.1 * rows) - 0.6 * t[None, :]
    ages = np.arange(n) % 4
    change = 60.0 * np.cos(np.arange(n, dtype=float) * 0.7)

    for mode in ("hold", "trend", "learned"):
        out = fill(hist, ages, mode, change if mode == "learned" else None)
        assert out.shape == (n, 24)
        assert np.all(np.isfinite(out))
        for i in range(n):
            a = int(ages[i])
            if a == 0:
                assert np.array_equal(out[i], hist[i])
                continue
            assert np.array_equal(out[i, a:], hist[i, :24 - a])
            base = hist[i, 0]
            if mode == "hold":
                expected = np.full(a, base)
            elif mode == "trend":
                slope = float(np.clip((hist[i, 0] - hist[i, 3]) / 3.0, -10.0, 10.0))
                expected = base + slope * np.arange(a, 0, -1, dtype=float)
            else:
                total = float(np.clip(change[i], -30.0 * a, 30.0 * a))
                expected = base + total * np.arange(a, 0, -1, dtype=float) / a
            assert np.allclose(out[i, :a], expected)

    edge = np.zeros((1, 24), dtype=float)
    edge[0, 0] = 100.0
    assert np.isclose(fill(edge, np.array([1]), "trend")[0, 0], 110.0)
    learned = fill(np.zeros((1, 24)), np.array([3]), "learned", np.array([1000.0]))
    assert np.allclose(learned[0, :3], [90.0, 60.0, 30.0])

    bad = [
        (np.zeros((2, 23)), np.zeros(2), "hold", None),
        (np.full((2, 24), np.nan), np.zeros(2), "hold", None),
        (np.zeros((2, 24)), np.array([0, 4]), "hold", None),
        (np.zeros((2, 24)), np.zeros(2), "learned", None),
        (np.zeros((2, 24)), np.zeros(2), "bad", None),
    ]
    for args in bad:
        try:
            fill(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("validation failed")
    return True
