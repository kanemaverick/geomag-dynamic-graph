"""Sequential hazard composition and conditional risk sets."""
import numpy as np


def compose(h):
    """Map conditional hazards [N,3] to unconditional [N,4] (none, short, med, far)."""
    try:
        arr = np.asarray(h)
    except (TypeError, ValueError) as exc:
        raise ValueError("h must be a numeric [N,3] array") from exc
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.dtype.kind not in "iuf":
        raise ValueError("h must be a numeric [N,3] array")
    a = arr.astype(np.float64, copy=False)
    if not np.isfinite(a).all() or ((a < 0.0) | (a > 1.0)).any():
        raise ValueError("h values must be finite probabilities in [0,1]")
    s0, s1, s2 = 1.0 - a[:, 0], 1.0 - a[:, 1], 1.0 - a[:, 2]
    # Unconditional masses: none, short, medium, far.
    return np.column_stack((s0 * s1 * s2, a[:, 0], s0 * a[:, 1], s0 * s1 * a[:, 2]))


def risksets(y):
    """Yield (original indices, binary labels) for three sequential risk sets."""
    try:
        arr = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a 1D integer array in {0,1,2,3}") from exc
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ValueError("y must be a 1D integer array in {0,1,2,3}")
    if arr.size and (arr.min() < 0 or arr.max() > 3):
        raise ValueError("y values must be in {0,1,2,3}")
    yy = arr.astype(np.int64, copy=False)
    for cls in (1, 2, 3):
        # Category 0 stays at risk; earlier event classes leave the risk set.
        idx = np.flatnonzero((yy == 0) | (yy >= cls))
        yield idx, (yy[idx] == cls).astype(np.int8)
