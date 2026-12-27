"""Paired 48-hour non-circular moving-block bootstrap for geomagnetic RMSE."""

import numpy as np


def evaluate(y, base, candidate):
    """Return horizon RMSEs, positive gain (nT), 95% bootstrap CI, and n."""
    y = np.asarray(y, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != 3:
        raise ValueError("y must have shape [N, 3]")
    if base.shape != y.shape or candidate.shape != y.shape:
        raise ValueError("y, base and candidate must have identical shapes")
    n = int(y.shape[0])
    if n < 1:
        raise ValueError("at least one sample is required")
    if not (np.isfinite(y).all() and np.isfinite(base).all()
            and np.isfinite(candidate).all()):
        raise ValueError("all input values must be finite")

    # Per-row squared errors keep the three forecasts paired row-by-row.
    base_sq = (y - base) ** 2
    cand_sq = (y - candidate) ** 2
    base_h = np.sqrt(base_sq.mean(axis=0))
    cand_h = np.sqrt(cand_sq.mean(axis=0))
    base_mean = float(base_h.mean())
    cand_mean = float(cand_h.mean())
    gain = base_mean - cand_mean  # nT; positive means candidate is better
    gain_pct = (100.0 * gain / base_mean) if base_mean > 0.0 else float("nan")

    # Non-circular 48 h blocks: starts in [0, N-48], sampled with replacement.
    block_len = min(48, n)
    n_blocks = (n + block_len - 1) // block_len
    n_boot = 2000
    rng = np.random.default_rng(42)
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block_len, dtype=np.int64)
    gains = np.empty(n_boot, dtype=np.float64)
    # Process replicates in batches to avoid materializing a [2000, N, 3] array.
    batch = 100
    for i in range(0, n_boot, batch):
        j = min(i + batch, n_boot)
        idx = (starts[i:j, :, None] + offsets).reshape(j - i, -1)[:, :n]
        b_rmse = np.sqrt(base_sq[idx].mean(axis=1))
        c_rmse = np.sqrt(cand_sq[idx].mean(axis=1))
        gains[i:j] = b_rmse.mean(axis=1) - c_rmse.mean(axis=1)
    ci95 = np.percentile(gains, [2.5, 97.5])
    return {
        "base_h": [float(v) for v in base_h],
        "candidate_h": [float(v) for v in cand_h],
        "gain": float(gain),
        "gain_pct": float(gain_pct),
        "ci95": [float(v) for v in ci95],
        "n": n,
    }
