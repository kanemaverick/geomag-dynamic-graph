"""Precursor features for low/mid-latitude positive-jump storm forecasting.

Inputs are row-aligned by issue hour t (oldest column first, latest = t):
dst,bz,speed,pressure [N,6]; field [N,6,S] hourly station dH (nT/h); lat [S].
NaN denotes missing. Features are computed per row only; no cross-row scaling.
Columns: 0-1 Dst fall speed/acceleration, 2-3 E enhancement/persistence,
4-5 pressure pulse/release, 6-7 low-mid dH fall acceleration/new negative turn,
8-9 high-low response-age difference/spatial negative coverage.
"""
import numpy as np


def features(dst, bz, speed, pressure, field, lat):
    """Return finite float array [N,10]; missing inputs or empty regions give 0."""
    dst = np.asarray(dst, dtype=float)
    bz = np.asarray(bz, dtype=float)
    speed = np.asarray(speed, dtype=float)
    pressure = np.asarray(pressure, dtype=float)
    field = np.asarray(field, dtype=float)
    lat = np.asarray(lat, dtype=float).ravel()
    N = dst.shape[0]
    if N == 0:
        return np.zeros((0, 10), dtype=float)
    out = np.zeros((N, 10), dtype=float)

    # Family 1: Dst 3h fall speed (nT/h) and fall acceleration (nT/h^2); >0 = falling/accelerating.
    d1, d2, d3 = dst[:, -1], dst[:, -2], dst[:, -3]
    ok12 = np.isfinite(d1) & np.isfinite(d2)
    out[:, 0] = np.where(np.isfinite(d1 + dst[:, -4]), (dst[:, -4] - d1)/3., 0.)
    out[:, 1] = np.where(ok12 & np.isfinite(d3), 2.0 * d2 - d1 - d3, 0.0)

    # Family 2: southward driving E=max(-Bz,0)*speed/1000 (mV/m);
    # col2 = recent 2h minus preceding 4h valid mean E (mV/m, >0 = enhanced),
    # col3 = fraction of the 6h window with E>0.5 mV/m (unitless, missing hours count as 0).
    E = np.where(np.isfinite(bz) & np.isfinite(speed), np.maximum(-bz, 0.0) * speed / 1000.0, np.nan)
    e_ok = np.isfinite(E)
    E0 = np.where(e_ok, E, 0.0)
    a = e_ok[:, -2:].sum(1)
    b = e_ok[:, :-2].sum(1)
    diff = E0[:, -2:].sum(1)/a.clip(min=1) - E0[:, :-2].sum(1)/b.clip(min=1)
    out[:, 2] = np.where((a > 0) & (b > 0), diff, 0.)
    out[:, 3] = (e_ok & (E0 > 0.5)).sum(axis=1) / 6.0

    # Family 3: dynamic-pressure pulse (nPa above 6h mean, >0 = compression) and
    # release (nPa below 6h peak, >0 = pressure has fallen from peak).
    p_ok = np.isfinite(pressure)
    P0 = np.where(p_ok, pressure, 0.0)
    p_cnt = p_ok.sum(axis=1)
    p_mean = np.where(p_cnt > 0, P0.sum(axis=1) / np.maximum(p_cnt, 1), 0.0)
    p_max = np.where(p_ok, pressure, -np.inf).max(axis=1)
    p_max = np.where(p_cnt > 0, p_max, 0.0)
    out[:, 4] = np.where(p_ok[:, -1], pressure[:, -1] - p_mean, 0.0)
    out[:, 5] = np.where(p_ok[:, -1], p_max - pressure[:, -1], 0.0)

    # Station latitude masks: low/mid |lat|<=60 deg; high |lat|>60 deg; NaN lat excluded.
    low = np.isfinite(lat) & (np.abs(lat) <= 60.0)
    high = np.isfinite(lat) & (np.abs(lat) > 60.0)
    known = low | high
    S = field.shape[2]
    if S > 0:
        # Family 4: low/mid dH fall acceleration (nT/h^2; >0 = decline steepening)
        # and fraction newly turning negative (prev>=0, now<0) among valid low/mid pairs.
        f_prev, f_now = field[:, -2, :], field[:, -1, :]
        pair_ok = np.isfinite(f_prev) & np.isfinite(f_now)
        sel = pair_ok & low[None, :]
        cnt = sel.sum(axis=1)
        acc = f_prev - f_now
        out[:, 6] = np.where(cnt > 0, np.where(sel, acc, 0.0).sum(axis=1) / np.maximum(cnt, 1), 0.0)
        turn = sel & (f_prev >= 0.0) & (f_now < 0.0)
        out[:, 7] = np.where(cnt > 0, turn.sum(axis=1) / np.maximum(cnt, 1), 0.0)

        # Family 5: response age = hours since each station's strongest negative dH in 6h;
        # col8 = high mean age - low/mid mean age (h; >0 = high latitude peaks earlier);
        # col9 = spatial expansion = fraction of known-lat valid stations with dH<0 at t.
        finite = np.isfinite(field)
        peak = np.argmin(np.where(finite, field, np.inf), axis=1)
        has_neg = np.any(finite & (field < 0.0), axis=1)
        age = 5.0 - peak
        hsel, lsel = has_neg & high[None, :], has_neg & low[None, :]
        hc, lc = hsel.sum(axis=1), lsel.sum(axis=1)
        h_age = np.where(hc > 0, np.where(hsel, age, 0.0).sum(axis=1) / np.maximum(hc, 1), 0.0)
        l_age = np.where(lc > 0, np.where(lsel, age, 0.0).sum(axis=1) / np.maximum(lc, 1), 0.0)
        out[:, 8] = np.where((hc > 0) & (lc > 0), h_age - l_age, 0.0)
        now_ok = np.isfinite(f_now) & known[None, :]
        vc = now_ok.sum(axis=1)
        out[:, 9] = np.where(vc > 0, (now_ok & (f_now < 0.0)).sum(axis=1) / np.maximum(vc, 1), 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
