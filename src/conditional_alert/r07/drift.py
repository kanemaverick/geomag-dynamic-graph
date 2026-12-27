"""Causal median adjustment for one year of hourly linear scores."""
import numpy as np

WINDOW_HOURS = 720
MIN_SUPPORT = 168
LIMIT = float(np.log(2.))


def _finite_vector(values):
    z = np.ascontiguousarray(values, dtype=np.float64)
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("expected a finite vector")
    return z


def reference(training_logits):
    """Use exactly the common fitting rows of one unadjusted model."""
    z = _finite_vector(training_logits)
    if not z.size:
        raise ValueError("empty fitting sample")
    with np.errstate(over="raise", invalid="raise"):
        return float(np.median(z))


def annual(hours, eligible, logits, center):
    """Adjust a single year, calling afresh for each validation or evaluation year.

    Hours must be nonnegative and strictly increasing. Missing hours count
    towards the window duration. Current eligibility only affects later
    windows. The caller applies expit to the returned linear scores.
    """
    t = np.asarray(hours)
    ok = np.asarray(eligible)
    z = _finite_vector(logits)
    if (t.shape != z.shape or t.dtype.kind not in "iu" or ok.shape != z.shape
            or ok.dtype.kind != "b" or np.ndim(center) != 0 or not np.isfinite(center)):
        raise ValueError("unaligned hours, eligibility, logits or invalid reference")
    t = t.astype(np.int64, copy=False)
    if (t < 0).any() or (t[1:] <= t[:-1]).any():
        raise ValueError("hours must ascend strictly within one year")
    history = z[ok]
    clock = t[ok]
    lo = np.searchsorted(clock, t - WINDOW_HOURS, side="left")
    hi = np.searchsorted(clock, t, side="left")
    n = hi - lo
    ready = n >= MIN_SUPPORT
    q = np.full(z.shape, np.nan)
    shift = np.zeros_like(z)
    with np.errstate(over="raise", invalid="raise"):
        for i in np.flatnonzero(ready):
            q[i] = np.median(history[lo[i]:hi[i]])
        shift[ready] = q[ready] - float(center)
        lower = shift < -LIMIT
        upper = shift > LIMIT
        np.clip(shift, -LIMIT, LIMIT, out=shift)
        adjusted = z - shift
    return dict(logits=adjusted, count=n, median=q, shift=shift,
                lower=lower, upper=upper)
