"""Row-local redistribution of five mutually exclusive first-crossing states."""
import numpy as np

MASS = ("R", "p0", "E", "F", "remaining")
TOL = 1e-10


def audit(mass, hit=None):
    """Validate all five states before any fallback. Return the largest sum error."""
    a = np.asarray(mass)
    if a.ndim != 2 or a.shape[1] != 5 or not len(a) or a.dtype != np.float64:
        raise ValueError("expected non-empty float64 matrix with five columns")
    bad = (~np.isfinite(a) | (a < 0.) | (a > 1.)).any(axis=1)
    if bad.any():
        raise ValueError(f"invalid class probability at row {np.flatnonzero(bad)[0]}")
    error = np.abs(a.sum(axis=1) - 1.)
    bad = error > TOL
    if bad.any():
        raise ValueError(f"mass sum error at row {np.flatnonzero(bad)[0]}")
    if hit is not None:
        h = np.asarray(hit)
        if h.shape != (len(a),) or h.dtype != np.float64:
            raise ValueError("invalid H shape or dtype")
        bad = (~np.isfinite(h) | (h < 0.) | (h > 1.)
               | (np.abs(h - (a[:, 1] + a[:, 2])) > TOL))
        if bad.any():
            raise ValueError(f"inconsistent H at row {np.flatnonzero(bad)[0]}")
    return float(error.max())


def redistribute(base, source):
    """Allocate the first four masses of base in the proportions from source.

    Return the five columns, H, and a Boolean mask of rows that fell back to
    base. A zero total in base takes precedence over a zero source sum.
    """
    base = np.asarray(base)
    source = np.asarray(source)
    audit(base)
    audit(source)
    if base.shape != source.shape:
        raise ValueError("unaligned probability arrays")
    q = base[:, :4].sum(axis=1)
    s = source[:, :4].sum(axis=1)
    zero = q == 0.
    fallback = (q > 0.) & (s == 0.)
    regular = (q > 0.) & (s > 0.)
    out = np.zeros_like(base)
    out[:, 4] = 1. - q
    # Divide before multiplying. Even a very small positive s is informative.
    out[regular, :4] = q[regular, None] * (source[regular, :4] / s[regular, None])
    out[fallback] = base[fallback]
    out[zero, 4] = 1.
    hit = out[:, 1] + out[:, 2]
    audit(out, hit)
    mismatch = np.abs(out[:, :4].sum(axis=1) - q) > TOL
    if mismatch.any():
        raise ValueError(f"near mass changed at row {np.flatnonzero(mismatch)[0]}")
    return out, hit, fallback
