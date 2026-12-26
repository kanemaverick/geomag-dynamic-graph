"""Construct one fixed design without reading labels or updating fitted state."""
import numpy as np


def raw_main_design(context, station, residual, valid):
    """Return intercept, common predictors, raw main effects and residual interactions."""
    context = np.asarray(context, dtype=np.float64)
    station = np.asarray(station, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    valid = np.asarray(valid)
    if context.ndim != 2 or context.shape[1] != 35:
        raise ValueError("expected 35 context columns")
    n = len(context)
    if not (station.shape == residual.shape == valid.shape == (n, 14) and valid.dtype == bool):
        raise ValueError("expected two response matrices and one Boolean mask of shape (n, 14)")
    if not (np.isfinite(context).all() and np.isfinite(station[valid]).all()
            and np.isfinite(residual[valid]).all()):
        raise ValueError("nonfinite observed value")
    z = np.zeros((n, 64), dtype=np.float64)
    z[:, 0] = 1.0
    z[:, 1:36] = context
    z[:, 36:50] = np.tanh(np.where(valid, station, 0.0) / 2.0)
    driver = np.tanh(np.maximum(context[:, 26], 0.0) / 2.0)
    u = np.tanh(np.where(valid, residual, 0.0) / 2.0)
    z[:, 50:64] = u * driver[:, None]
    return z
