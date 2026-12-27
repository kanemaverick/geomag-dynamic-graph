"""Paired substitutions of two series and their matched controls, one full year per call."""
import numpy as np


INPUTS = {
    "F": ("A", "Q"),
    "F_AV": ("A", "QM"),
    "F_UQ": ("AM", "Q"),
    "F_UV": ("AM", "QM"),
}
PAIRS = (("F", "F_AV"), ("F", "F_UQ"), ("F", "F_UV"),
         ("F_AV", "F_UV"), ("F_UQ", "F_UV"))


def pair(arm, a, am, q, qm):
    """Select the trajectory and short-window streams, preserving every hour."""
    if arm not in INPUTS:
        raise ValueError("unknown arm")
    data = {}
    for key, x in zip(("A", "AM", "Q", "QM"), (a, am, q, qm)):
        v = np.asarray(x, dtype=np.float64)
        if v.ndim != 1 or not v.size or not np.isfinite(v).all() or np.any((v < 0.) | (v > 1.)):
            raise ValueError("expected finite one-dimensional scores in [0,1]")
        data[key] = v
    if len({len(v) for v in data.values()}) != 1:
        raise ValueError("streams must share a clock")
    left, right = INPUTS[arm]
    return data[left], data[right]


def design(arm, a, am, q, qm):
    """Five chronological columns. Reset differences at the first row of each annual call."""
    left, right = pair(arm, a, am, q, qm)
    x, y = np.log1p(100. * left), np.log1p(100. * right)
    return np.column_stack((x, y, np.minimum(x, y), np.diff(x, prepend=x[0]),
                            np.diff(y, prepend=y[0])))
