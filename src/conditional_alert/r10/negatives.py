"""Training-only selectors for high-scoring hours. NumPy, no input files."""
import numpy as np


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def year_masks(a, q, lead, four):
    """Call once per training year after applying eligibility and follow-up masks.

    Values of four are the consecutive target observations for hours -1..2.
    Returned masks stay in the original chronological order.
    """
    a, q, lead = np.asarray(a, dtype=np.float64), np.asarray(q, dtype=np.float64), np.asarray(lead)
    four = np.asarray(four, dtype=np.float64)
    _check(a.ndim == 1 and q.shape == lead.shape == a.shape, "aligned vectors")
    n = len(a)
    _check(four.shape == (n, 4) and np.isfinite(four).all(), "complete four-hour labels")
    _check(all(((0 <= p) & (p <= 1)).all() for p in (a, q)), "score range")
    _check(lead.dtype.kind == "i" and np.isin(lead, [-1, 0, 1, 2, 3, 4, 99]).all(), "lead")
    top = (n + 49) // 50
    risk = np.maximum(a, q)
    high = np.zeros(n, dtype=bool)
    if n:
        boundary = np.partition(risk, n-top)[n-top]
        high = (risk > 0) & (risk >= boundary)
    negative = high & ~np.isin(lead, (0, 1, 2))
    distant = negative & (four.min(axis=1) > -40.)
    return dict(V=np.zeros(n, dtype=bool), K=high, N=negative, D=distant)


def weights(selected):
    """Rescale once, after concatenating the corresponding annual masks."""
    selected = np.asarray(selected)
    _check(selected.ndim == 1 and len(selected) > 0 and selected.dtype == bool, "nonempty fold mask")
    w = np.where(selected, 4., 1.)
    return w * (len(w) / w.sum())
