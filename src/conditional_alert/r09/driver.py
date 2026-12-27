"""Visible wind and distance interactions for two chronological ranking streams.

Use one full, ordered UTC year at a time. The five input columns are the two
log-transformed streams, their minimum and their one-hour changes. D is the
latest *visible* Dst, not the current-hour outcome. No fitting occurs here.
"""
import numpy as np

ARMS = ("F", "D0", "D1", "D2")
FIELD = "vbs_sum3"
SLOT = 15
BASE = ("x", "y", "min_xy", "dx", "dy")
MAIN = BASE + ("g", "hD")
COLUMNS = {"F": BASE, "D0": MAIN, "D1": MAIN + ("g_d", "hD_d"),
           "D2": MAIN + ("g_r", "hD_r")}


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate_wind(names, slots):
    """Check compact order before using the frozen, zero-based field."""
    names, slots = tuple(names), tuple(slots)
    _require(slots == (*range(25), *range(35, 39)) and len(names) == len(slots)
             and names.count(FIELD) == 1 and names[SLOT] == FIELD
             and names[SLOT - 1] == "coupling", "wrong wind field or layout")
    return SLOT


def context(t, W_std, D):
    """Read only the supplied rows and the frozen trailing three-hour field."""
    t = np.asarray(t)
    w, dst = (np.asarray(u, dtype=np.float64) for u in (W_std, D))
    _require(t.ndim == 1 and t.size and t.dtype.kind in "iu"
             and np.array_equal(t, np.arange(61, 61 + len(t))), "annual issue grid")
    _require(w.shape == (len(t), 29) and dst.shape == t.shape, "driver alignment")
    v = w[:, SLOT]
    _require(np.isfinite(v).all() and (np.abs(v) <= 8.).all()
             and np.isfinite(dst).all(), "invalid standardized wind or visible Dst")
    return np.column_stack((np.tanh(v / 2.), np.clip((dst + 50.) / 25., 0., 2.) - 1.))


def design(F, gh, arm):
    """Keep the supplied base columns intact. Never difference a filtered array."""
    _require(arm in ARMS, "unknown arm")
    base = np.ascontiguousarray(F, dtype=np.float64)
    ctx = np.asarray(gh, dtype=np.float64)
    _require(base.ndim == 2 and base.shape[1] == 5 and len(base)
             and ctx.shape == (len(base), 2), "design shape")
    _require(np.isfinite(base).all() and (np.abs(ctx) <= 1.).all(), "invalid rows")
    if arm == "F":
        return base
    if arm == "D0":
        return np.column_stack((base, ctx))
    x, y = base[:, 0], base[:, 1]
    effect = (x - y) / 2. if arm == "D1" else (x + y) / 2.
    return np.column_stack((base, ctx, ctx * effect[:, None]))
