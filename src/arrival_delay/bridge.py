"""Causal delay-aware features for geomagnetic storm warning.

Inputs, old -> new on the 6-hour axis (index 5 = latest available):
  delta [N,6,S]: horizontal-field magnitude increments (nT/h) to t-s;
                 positive = H increasing.
  lat [S]: geomagnetic latitude (deg); |lat|<=55 low/mid, >55 high.
  bz [N,6]: IMF Bz (nT), positive northward; southward=max(-Bz,0).
  v [N,6]: solar-wind speed (km/s).
  p [N,6]: dynamic pressure (nPa).
  dst [N,6]: Dst (nT).
NaN = missing. Uses only the current row's causal 6 h window; no future
or batch statistics. Returns finite float [N,10]; empty groups -> 0.
"""
import numpy as np

_KC = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=float)


def _clean(x):
    x = np.asarray(x, dtype=float)
    return np.where(np.isfinite(x), x, np.nan)


def _mean(x, axis=-1):
    ok = np.isfinite(x)
    n = ok.sum(axis=axis)
    s = np.where(ok, x, 0.0).sum(axis=axis)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _slope(x):
    """Least-squares slope per hour over the last axis (NaN-aware)."""
    ok = np.isfinite(x)
    n = ok.sum(-1)
    xm = _mean(x, -1)[..., None]
    kbar = np.where(ok, _KC, 0.0).sum(-1) / np.maximum(n, 1)
    kd = _KC - kbar[..., None]
    num = np.where(ok, kd * (x - xm), 0.0).sum(-1)
    den = np.where(ok, kd * kd, 0.0).sum(-1)
    return np.where((n >= 2) & (den > 0), num / np.maximum(den, 1e-12), np.nan)


def _last(x):
    """Last finite value along the last axis, else NaN."""
    ok = np.isfinite(x)
    idx = np.where(ok, np.arange(x.shape[-1]), -1).max(-1)
    val = np.take_along_axis(x, np.maximum(idx, 0)[..., None], -1)[..., 0]
    return np.where(idx >= 0, val, np.nan)


def features(delta, lat, bz, v, p, dst):
    """Build 5x2 causal features; units/signs are documented below."""
    delta = _clean(delta)
    lat = np.asarray(lat, dtype=float).reshape(-1)
    bz, v, p, dst = (_clean(x) for x in (bz, v, p, dst))
    if delta.shape[0] == 0:
        return np.zeros((0, 10), dtype=float)
    delta = np.moveaxis(delta, 1, -1)  # [N,S,6], time last
    lat_ok = np.isfinite(lat)
    abs_lat = np.abs(lat)
    lm = lat_ok & (abs_lat <= 55.0)  # low/mid latitude
    hi = lat_ok & (abs_lat > 55.0)   # high latitude
    # Station amplitude |delta| (nT/h); fractional decay rate (1/h, >0 decaying).
    amp = np.abs(delta)
    amp_mean = _mean(amp, -1)
    decay = -_slope(amp) / (amp_mean + 1e-6)
    last = _last(delta)
    sign_last = np.sign(last)
    # Persistence: fraction of valid hours matching the last sign, zero if last is zero (0..1).
    persist = _mean(np.where(
        np.isfinite(delta) & np.isfinite(last)[..., None] & (last[..., None] != 0),
        (np.sign(delta) == sign_last[..., None]).astype(float), np.nan), -1)
    persist = np.where(np.isfinite(last) & (last == 0), 0.0, persist)
    # 1) Low/mid: decay (1/h) and signed direction coherence (dimensionless;
    #    +1 all increasing H, -1 all decreasing, 0 mixed/empty).
    f0 = _mean(np.where(lm[None, :], decay, np.nan), axis=1)
    f1 = _mean(np.where(lm[None, :], np.where(sign_last != 0, sign_last, np.nan), np.nan), axis=1)
    # 2) High-lat: sign persistence (0..1) and decay (1/h, >0 decaying).
    f2 = _mean(np.where(hi[None, :], persist, np.nan), axis=1)
    f3 = _mean(np.where(hi[None, :], decay, np.nan), axis=1)
    # 3) Southward drive=max(-Bz,0)*max(v,0)/1000 (mV/m); short
    #    (last 2 h) minus 6 h mean (>0 recent stronger) and persistence (0..1).
    drive = np.maximum(-bz, 0.0) * np.maximum(v, 0.0) / 1000.0
    f4 = _mean(drive[..., -2:], -1) - _mean(drive, -1)
    f5 = _mean(np.where(np.isfinite(drive), (drive > 0).astype(float), np.nan), -1)
    # 4) Pressure pulse (nPa): last-2 h mean minus 6 h mean (>0 pulse);
    #    Dst trend (nT/h): slope, negative = Dst deepening.
    f6 = _mean(p[..., -2:], -1) - _mean(p, -1)
    f7 = _slope(dst)
    # 5) Station x current solar wind (t = index 5): lagged low/mid recent
    #    |delta| (nT/h) * current southward Bz (nT) -> nT^2/h; high-lat
    #    persistence * current pressure pulse (nPa).
    amp_recent = _mean(amp[..., -2:], -1)
    lm_amp = _mean(np.where(lm[None, :], amp_recent, np.nan), axis=1)
    f8 = lm_amp * np.maximum(-bz[..., -1], 0.0)
    f9 = f2 * f6
    out = np.column_stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
