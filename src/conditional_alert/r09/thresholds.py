"""Shared-slope threshold tasks, expanded in observation-major order."""
import numpy as np

LEVELS = (-50, -40, -60)
ABSOLUTE = (0, 1, 2, 3, 7)
STATION_VALUES = tuple(range(25, 35)) + tuple(range(39, 43))
BLOCK = 4096


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _vector(v):
    x = np.asarray(v, dtype=np.float64)
    _check(x.ndim == 1 and np.isfinite(x).all(), "finite vector required")
    return x


def tasks(minimum, four, *, auxiliary):
    """Expand preselected, eligible, complete training hours; never use for prediction.

    four contains consecutive observations for relative hours -1, 0, 1, 2.
    lag=99 denotes no crossing of that task's level within those four hours.
    """
    mv = _vector(minimum)
    truth = np.asarray(four, dtype=np.float64)
    _check(type(auxiliary) is bool and len(mv) and np.all(mv > LEVELS[0]),
           "eligible fitting hours required")
    _check(truth.shape == (len(mv), 4) and np.isfinite(truth).all(), "four complete labels")
    levels = np.array(LEVELS if auxiliary else LEVELS[:1], dtype=np.int16)
    valid = mv[:, None] > levels[None, :]
    count = valid.sum(axis=1)
    row, col = np.nonzero(valid)
    k = levels[col]
    weight = 1. / count[row]
    lag = np.full(len(row), 99, dtype=np.int8)
    for j in range(4):
        hit = (lag == 99) & (truth[row, j] <= k)
        lag[hit] = j - 1
    u = np.where((lag == 1) | (lag == 2), 1., np.where(lag == 0, .25, 0.))
    _check(np.array_equal(np.bincount(row, weights=weight), np.ones(len(mv))),
           "weight per hour")
    return dict(row=row, k=k, target=u, weight=weight, lag=lag)


def design(X, D, *, masked, row=None, k=None):
    """Return 51 columns. Omit row and k together for full-clock -50 inference.

    X is the standardized 49-slot matrix, D the visible unscaled observation.
    The added columns use the distance only. No level identifier is included.
    """
    x = np.asarray(X, dtype=np.float64)
    d = _vector(D)
    _check(x.shape == (len(d), 49) and len(d) and np.isfinite(x).all(), "49 finite slots")
    _check(type(masked) is bool and ((row is None) == (k is None)), "paired row and level keys")
    if row is None:
        row = np.arange(len(d))
        k = np.full(len(d), LEVELS[0], dtype=np.int16)
    else:
        row, k = np.asarray(row), np.asarray(k)
        _check(row.ndim == 1 and len(row) and row.dtype.kind in "iu" and
               (row >= 0).all() and (row < len(d)).all(), "row bounds")
        _check(k.shape == row.shape and np.isin(k, LEVELS).all(), "crossing levels")
    out = np.empty((len(row), 51), dtype=np.float64)
    for start in range(0, len(row), BLOCK):
        sl = slice(start, start + BLOCK)
        key = row[sl]
        block = out[sl]
        block[:, :49] = x[key]
        block[:, ABSOLUTE] = 0.
        if masked:
            block[:, STATION_VALUES] = 0.
        distance = d[key] - k[sl]
        block[:, 49] = np.clip(distance / 20., 0., 8.)
        block[:, 50] = np.log1p(np.maximum(distance, 0.) / 10.)
    _check(np.isfinite(out).all(), "nonfinite transformed features")
    return out
