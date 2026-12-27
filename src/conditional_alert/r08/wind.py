"""Fixed solar-wind interactions for a bounded logistic offset."""
import numpy as np

FIELD = "vbs_sum3"
SLOT = 15
ARMS = ("Mg", "Pa", "Pg", "Qa", "Qg")


def field_slot(names, layout):
    """Check both the compact field index and its original design column."""
    names, layout = list(names), list(layout)
    if (len(names) != 29 or len(layout) != len(names)
            or names.count(FIELD) != 1 or names[SLOT] != FIELD
            or layout[SLOT] != SLOT or layout.count(SLOT) != 1):
        raise ValueError("unexpected three-hour coupling field or slot")
    return SLOT


def factor(design):
    """Use a frozen, standardized driver from the 64-column base design."""
    x = np.asarray(design, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 64:
        raise ValueError("expected 64 base columns")
    w = x[:, SLOT]
    if not np.isfinite(w).all() or (np.abs(w) > 8.).any():
        raise ValueError("invalid standardized coupling")
    return np.tanh(w / 2.)


def matrix(ready, xp, xq, g, arm):
    """Create four penalized columns. No row or time crosses a partition."""
    if arm not in ARMS:
        raise ValueError("unknown interaction")
    i = np.asarray(ready)
    p, q, g = (np.asarray(z, dtype=np.float64) for z in (xp, xq, g))
    if (i.ndim != 1 or not np.isin(i, [0, 1]).all()
            or any(z.shape != i.shape for z in (p, q, g))):
        raise ValueError("invalid readiness or mismatched vectors")
    if not np.isfinite(g).all() or (np.abs(g) > 1.).any():
        raise ValueError("invalid wind factor")
    ok = i.astype(bool, copy=False)
    for z in (p, q):
        if not np.isfinite(z[ok]).all() or (z[ok] < 0.).any() or (z[ok] > 8.).any():
            raise ValueError("invalid scaled amplitude")
    x = np.zeros((len(i), 4), dtype=np.float64)
    x[ok, 0] = 1.
    x[ok, 2] = g[ok]
    if arm != "Mg":
        x[ok, 1] = (p if arm[0] == "P" else q)[ok]
        if arm in ("Pg", "Qg"):
            x[ok, 3] = x[ok, 1] * g[ok]
    return x
