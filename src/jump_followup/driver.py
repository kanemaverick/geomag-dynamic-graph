"""Row-wise solar-wind features for storm-onset warning.

Inputs are 6-hour windows ordered oldest -> newest, ending at the
current hour t. Missing values are NaN. Outputs are finite [N, K].
"""

import numpy as np

# Physical clipping keeps extreme inputs finite without changing the
# sign or ordering of realistic solar-wind values.
_BZ_LIM = 100.0
_V_LIM = 3000.0
_P_LIM = 500.0


def _prepare(x, lo, hi):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 6:
        raise ValueError("each input must have shape [N, 6]")
    ok = np.isfinite(x)
    y = np.where(ok, x, 0.0)
    return np.clip(y, lo, hi), ok


def _masked_mean(x, mask, axis=1, default=0.0):
    """Mean over valid entries, returning default for empty slices."""
    x = np.where(mask, x, 0.0)
    cnt = mask.sum(axis=axis)
    tot = x.sum(axis=axis)
    out = np.full(tot.shape, default, dtype=np.float64)
    return np.divide(tot, cnt, out=out, where=cnt > 0)


def features(bz, v, p):
    bz, bz_ok = _prepare(bz, -_BZ_LIM, _BZ_LIM)
    v, v_ok = _prepare(v, 0.0, _V_LIM)
    p, p_ok = _prepare(p, 0.0, _P_LIM)

    n = bz.shape[0]
    if n == 0:
        return np.empty((0, 4), dtype=np.float64)

    # Southward IMF reconnection drive: E_y ~ v * max(0, -Bz).
    # Missing Bz/v is treated as no measured driving, not as a spike.
    bs = np.maximum(-bz, 0.0)
    drive = bs * v / 1000.0
    drive_ok = bz_ok & v_ok
    drive = np.where(drive_ok, drive, 0.0)

    # 1) Recent (last 2 h) southward driving: current energy input.
    recent_drive = drive[:, -2:].sum(axis=1) / 2.0

    # 2) 6 h mean southward driving: persistence of energy input.
    #    A one-hour pulse is diluted by the fixed 6 h denominator.
    sustained_drive = drive.sum(axis=1) / 6.0

    # Dynamic-pressure pulse contrast: last 2 h versus earlier 4 h.
    # Missing samples are ignored; if either side is empty, set zero.
    p_recent = _masked_mean(p[:, -2:], p_ok[:, -2:], axis=1)
    p_prior = _masked_mean(p[:, :-2], p_ok[:, :-2], axis=1)
    recent_cnt = p_ok[:, -2:].sum(axis=1)
    prior_cnt = p_ok[:, :-2].sum(axis=1)
    pulse = (p_recent - p_prior) / (p_prior + 5.0)  # 5 nPa scale
    pulse = np.where((recent_cnt > 0) & (prior_cnt > 0), pulse, 0.0)
    pulse = np.clip(pulse, -5.0, 5.0)

    # 4) Sustained dynamic pressure: 6 h average with missing as zero.
    #    High for persistent compression, low for a brief positive jump.
    sustained_p = p.sum(axis=1) / 6.0

    out = np.column_stack((recent_drive, sustained_drive, pulse, sustained_p))
    # Final guard against any numerical overflow/non-finite value.
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
