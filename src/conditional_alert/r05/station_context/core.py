"""Only the visible design changes. The path fit and distribution use the same numerical core."""
import numpy as np
from conditional_alert.r04 import joint_path as paths
from conditional_alert.r04.joint_path.features import M, S, validate_x, check

ARMS = ("context", "additive", "W", "M", "N42")
COUPLING = 14
DIVISOR = 2.
WIDTH = 49


def gate(x):
    """Fixed rowwise transformation of the standardized, visible coupling column."""
    validate_x(x)
    return np.tanh(x[:, COUPLING] / DIVISOR)


def slot_mask(arm):
    """A structural mask, separate from the per-hour 14-bit measurement mask."""
    check(arm in ARMS, "unknown interaction model")
    active = np.ones(2 * WIDTH, dtype=bool)
    if arm in ("W", "M"):
        active[list(S)] = False
    if arm == "W":
        active[list(M)] = False
    active[WIDTH:] = active[:WIDTH]
    if arm == "additive":
        active[WIDTH + np.asarray(S)] = False
    return active


def expand_view(x, arm, *, interactions=True):
    """Expand an already masked view. Pseudo values must have been drawn before expansion."""
    g = gate(x)
    bits = slot_mask(arm)
    check(isinstance(interactions, bool), "interactions must be boolean")
    closed = np.flatnonzero(~bits[:WIDTH])
    out = np.empty((len(x), WIDTH * 2), dtype=np.float64)
    for start in range(0, len(x), paths.FIT_BATCH):
        sl = slice(start, start + paths.FIT_BATCH)
        q = x[sl]
        check(not np.any(q[:, closed]), "closed view columns must be zero")
        out[sl, :WIDTH] = q
        if interactions:
            np.multiply(q, g[sl, None], out=out[sl, WIDTH:])
            if arm == "additive":
                out[sl, WIDTH + np.asarray(S)] = 0.
        else:
            out[sl, WIDTH:] = 0.
    return out


def design(x, arm, noise=None, *, interactions=True):
    """Mask or replace columns once and then form the second block, without rescaling."""
    view = "S" if arm in ("context", "additive") else arm
    a = paths.view_x(x, view, noise)
    return expand_view(a, arm, interactions=interactions)


def fit_view(x, y, arm, *, interactions=True):
    """Fit the four increments on a pre-masked 49-column view with a free intercept."""
    return paths.fit(expand_view(x, arm, interactions=interactions), y)


def predict(model, bank, x, d, arm):
    """Score only the current visible rows using the pre-fitted joint residual library."""
    mean = model.absolute_mean(expand_view(x, arm), d)
    out = bank.forecast(mean)
    return paths.early(out.joint), mean, out
