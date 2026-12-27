"""Causal half-step transforms of one complete year of linear predictors."""
import numpy as np


def phase(z):
    """Return original, forward half-step and smoothed linear predictors.

    Supply a chronological hourly vector, including hours ineligible for issue.
    Call anew for each year. Apply the same sigmoid to each returned series.
    """
    a=np.asarray(z,dtype=np.float64)
    if a.ndim!=1 or not a.size or not np.isfinite(a).all():
        raise ValueError("one finite nonempty annual vector required")
    with np.errstate(over="raise",invalid="raise"):
        dz=np.diff(a,prepend=a[0])
        return a.copy(), a+0.5*dz, a-0.5*dz
