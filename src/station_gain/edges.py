"""Pairwise adjacency builders for the geomagnetic graph ablation.

Pure NumPy. Every batch item is processed independently; no batch-level
statistics are used.
"""

import numpy as np

_MODES = ("identity", "static", "dynamic")


def _row_normalize(a):
    """Row-normalize a non-negative adjacency; zero rows stay zero."""
    row_sum = a.sum(axis=-1, keepdims=True)
    out = np.zeros_like(a)
    np.divide(a, row_sum, out=out, where=row_sum > 0.0)
    return out


def _positive_correlation(x):
    """Pairwise positive Pearson correlation over commonly valid hours.

    A pair (i, j) is eligible only when it has at least 12 hours for which
    both series are finite. Negative correlations are clipped to zero.
    """
    finite = np.isfinite(x)
    v = finite.astype(np.float64)
    x0 = np.where(finite, x, 0.0)
    xv = x0 * v
    x2v = (x0 * x0) * v

    vt = np.swapaxes(v, 1, 2)
    xvt = np.swapaxes(xv, 1, 2)
    x2vt = np.swapaxes(x2v, 1, 2)

    count = vt @ v                       # common valid hours
    sum_i = xvt @ v                      # sum of x_i over common hours
    sum_j = vt @ xv                      # sum of x_j over common hours
    sum_xy = xvt @ xv                    # sum of x_i * x_j
    sum_xx_i = x2vt @ v                  # sum of x_i^2
    sum_xx_j = vt @ x2v                  # sum of x_j^2

    n = np.where(count > 0.0, count, 1.0)
    cov = sum_xy - (sum_i * sum_j) / n
    var_i = np.maximum(sum_xx_i - (sum_i * sum_i) / n, 0.0)
    var_j = np.maximum(sum_xx_j - (sum_j * sum_j) / n, 0.0)
    denom = np.sqrt(var_i * var_j)

    ok = (count >= 12.0) & (denom > 0.0)
    corr = np.zeros_like(sum_xy)
    np.divide(cov, denom, out=corr, where=ok)
    return np.clip(corr, 0.0, 1.0)


def adjacency(x, geo, mode):
    """Build row-normalized [B, K, K] adjacency matrices.

    Parameters
    ----------
    x : array_like, shape [B, 24, K]
        Horizontal-field magnitude differences, ordered from oldest to newest.
        Missing entries are NaN.
    geo : array_like, shape [K, K]
        Non-negative fixed geographic similarity matrix.
    mode : {"identity", "static", "dynamic"}
        * identity: no inter-node edges.
        * static: inter-node weights from ``geo``.
        * dynamic: positive pairwise correlation over the 24-hour window,
          using only pairs with at least 12 commonly valid hours.

    Notes
    -----
    Nodes with a missing value at the final time step are removed from both
    rows and columns. A unit self-loop is added to every remaining valid node.
    Row normalization follows; rows with no valid weight remain all zero.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError("x must have shape [B, 24, K]")

    B, _, K = x.shape
    valid = np.isfinite(x[:, -1, :])          # [B, K]

    if mode == "identity":
        base = np.zeros((B, K, K), dtype=np.float64)
    else:
        geo_arr = np.asarray(geo, dtype=np.float64)
        if geo_arr.shape != (K, K):
            raise ValueError("geo must have shape [K, K]")
        if mode == "static":
            geo_arr = np.where(
                np.isfinite(geo_arr), np.maximum(geo_arr, 0.0), 0.0
            )
            base = np.broadcast_to(geo_arr, (B, K, K)).copy()
        else:
            base = _positive_correlation(x)

    # Remove nodes that are missing at the final time step.
    node_mask = valid[:, :, None] & valid[:, None, :]
    a = base * node_mask

    # Add a valid self-loop to every node present at the final time step.
    idx = np.arange(K)
    a[:, idx, idx] = valid.astype(np.float64)

    return _row_normalize(a)
