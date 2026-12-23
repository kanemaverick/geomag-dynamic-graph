"""Causal geomagnetic + solar-wind dataset loader and dynamic/static/permuted graph builders.

Guarantees:
- Atomic load with np.load(path, allow_pickle=False).
- Strict hourly alignment: missing observations are NEVER dropped before shifting t-k / t+h.
- Strict causality: every feature, baseline, and graph at forecast issue time t uses ONLY <= t.
- Strict split boundary isolation: train targets never enter val/test; val/test inputs never cross prior split boundary.
- On-the-fly batch graph construction keeps RAM usage tiny (<400 MB) and prevents leakage by design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import ExperimentConfig

# IGRF-13 centered dipole North Pole (degrees) for subsolar MLT calculation
DIPOLE_POLE_LAT_DEG = 80.65
DIPOLE_POLE_LON_DEG = -72.68


def compute_subsolar_mlon_deg(times_h: np.ndarray) -> np.ndarray:
    """Compute subsolar geomagnetic longitude (degrees in [-180, 180)) for UTC datetime64[h]."""
    ts = pd.to_datetime(times_h)
    # Day of year (1..366) and UTC hour at interval center (t + 0.5h) or start (t)
    # Timestamp marks interval start; at hour end t, we use interval midpoint t+0.5h for physical solar position.
    doy = ts.day_of_year.to_numpy(dtype=np.float64)
    ut_hour = ts.hour.to_numpy(dtype=np.float64) + 0.5

    # Approximate solar declination (radians)
    gamma = 2.0 * np.pi * (doy - 1.0 + (ut_hour - 12.0) / 24.0) / 365.25
    decl_rad = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
    )
    # Subsolar geographic longitude (radians)
    lon_sun_rad = np.deg2rad((12.0 - ut_hour) * 15.0)

    # Unit vector of subsolar point in geographic Cartesian frame
    cos_d = np.cos(decl_rad)
    sx = cos_d * np.cos(lon_sun_rad)
    sy = cos_d * np.sin(lon_sun_rad)
    sz = np.sin(decl_rad)

    # Rotate into centered dipole geomagnetic coordinates
    lat_p = math.radians(DIPOLE_POLE_LAT_DEG)
    lon_p = math.radians(DIPOLE_POLE_LON_DEG)
    sin_lp, cos_lp = math.sin(lat_p), math.cos(lat_p)
    sin_ln, cos_ln = math.sin(lon_p), math.cos(lon_p)

    # Standard geographic -> centered-dipole rotation
    # x_m points toward prime geomagnetic meridian, y_m 90 deg east, z_m toward dipole north pole
    x_m = sin_lp * cos_ln * sx + sin_lp * sin_ln * sy - cos_lp * sz
    y_m = -sin_ln * sx + cos_ln * sy
    mlon_sun_deg = np.rad2deg(np.arctan2(y_m, x_m))
    return mlon_sun_deg.astype(np.float32)


def compute_mlt_sin_cos(times_h: np.ndarray, mlon_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return sin(MLT), cos(MLT) arrays of shape (T, N) in float32."""
    mlon_sun = compute_subsolar_mlon_deg(times_h)  # (T,)
    # MLT in hours: 12 + (mlon - mlon_sun) / 15
    angle_rad = np.deg2rad(180.0 + (mlon_deg[None, :] - mlon_sun[:, None]))
    return np.sin(angle_rad).astype(np.float32), np.cos(angle_rad).astype(np.float32)


def haversine_distance_km(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distance matrix (N, N) in km."""
    lat = np.deg2rad(lat_deg.astype(np.float64))
    lon = np.deg2rad(lon_deg.astype(np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
    return (6371.0 * c).astype(np.float32)


def build_static_geo_base(lat_deg: np.ndarray, lon_deg: np.ndarray, length_scale_km: float) -> np.ndarray:
    """Static geographic distance kernel A_geo (N, N) with zero diagonal and finite non-negative weights."""
    dist = haversine_distance_km(lat_deg, lon_deg)
    a_geo = np.exp(-dist / max(length_scale_km, 1.0)).astype(np.float32)
    np.fill_diagonal(a_geo, 0.0)
    a_geo = np.where(np.isfinite(a_geo), np.maximum(a_geo, 0.0), 0.0).astype(np.float32)
    return a_geo


def _causal_rolling_median_2d(arr: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Strictly causal rolling median along axis 0 for 2D array (T, N)."""
    df = pd.DataFrame(arr.astype(np.float32, copy=False))
    med = df.rolling(window=window, min_periods=min_periods).median().to_numpy(dtype=np.float32)
    return med


def _ensure_regular_hourly_grid(raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Ensure time axis is strictly uniform 1-hour UTC grid without dropping gaps."""
    time_h = raw["time"].astype("datetime64[h]")
    if len(time_h) == 0:
        raise ValueError("Empty time array in hourly.npz")
    diffs = np.diff(time_h).astype(np.int64)
    if np.all(diffs == 1):
        out = dict(raw)
        out["time"] = time_h
        return out
    if np.any(diffs <= 0):
        raise ValueError("Non-monotonic or duplicate timestamps found in hourly.npz")

    # Reindex onto continuous 1-hour grid, filling missing timestamps with NaN
    t0, t1 = time_h[0], time_h[-1]
    full_time = np.arange(t0, t1 + np.timedelta64(1, "h"), np.timedelta64(1, "h"))
    idx = (time_h - t0).astype(np.int64)
    T_full = len(full_time)
    N = raw["B"].shape[1]

    out = dict(raw)
    out["time"] = full_time
    B_full = np.full((T_full, N, 3), np.nan, dtype=np.float32)
    B_full[idx] = raw["B"].astype(np.float32)
    out["B"] = B_full
    for key in ("dst", "bz", "speed", "density", "pressure"):
        arr = np.full((T_full,), np.nan, dtype=np.float32)
        arr[idx] = raw[key].astype(np.float32)
        out[key] = arr
    return out


def load_hourly_npz(path: str | Path) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Atomically load study/data/hourly.npz with allow_pickle=False and extract metadata."""
    path = Path(path)
    required = {"time", "codes", "lat", "lon", "mlat", "mlon", "B", "dst", "bz", "speed", "density", "pressure"}
    meta: Dict[str, str] = {}
    raw: Dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        missing = required - keys
        if missing:
            raise KeyError(f"hourly.npz missing required keys: {sorted(missing)}")
        for k in z.files:
            val = z[k]
            if k in required:
                raw[k] = val
            else:
                # Preserve metadata fields (e.g., mlat_method / coord_method / source)
                if val.ndim == 0:
                    meta[k] = str(val.item())
                elif val.size <= 16:
                    meta[k] = str(val.tolist())
                else:
                    meta[k] = f"array{val.shape}:{val.dtype}"
    raw = _ensure_regular_hourly_grid(raw)
    meta["n_hours"] = str(len(raw["time"]))
    meta["n_stations"] = str(len(raw["codes"]))
    meta["time_start"] = str(raw["time"][0])
    meta["time_end"] = str(raw["time"][-1])
    return raw, meta


@dataclass
class NormalizationStats:
    node_mean: np.ndarray    # (F_node_cont,)
    node_std: np.ndarray     # (F_node_cont,)
    glob_mean: np.ndarray    # (F_glob_cont,)
    glob_std: np.ndarray     # (F_glob_cont,)
    dst_scale: float


@dataclass
class PreparedData:
    time: np.ndarray                  # (T,) datetime64[h]
    codes: np.ndarray                 # (N,) unicode
    lat: np.ndarray                   # (N,) float32
    lon: np.ndarray                   # (N,) float32
    mlat: np.ndarray                  # (N,) float32
    mlon: np.ndarray                  # (N,) float32
    dst: np.ndarray                   # (T,) float32 (raw nT, NaN preserved)
    bz: np.ndarray                    # (T,) float32
    speed: np.ndarray                 # (T,) float32
    density: np.ndarray               # (T,) float32
    pressure: np.ndarray              # (T,) float32
    node_features: np.ndarray         # (T, N, 12) float32 (standardized, NaNs filled to 0 with explicit mask)
    global_features: np.ndarray       # (T, 14) float32 (standardized, NaNs filled to 0 with explicit masks)
    h_series: np.ndarray              # (T, N) float32 (horizontal intensity H = sqrt(X^2+Y^2), NaN preserved)
    dh_series: np.ndarray             # (T, N) float32 (1h horizontal diff H(t)-H(t-1), NaN preserved)
    static_geo_adj: np.ndarray        # (N, N) float32 (unmasked distance kernel, zero diag)
    split_indices: Dict[str, np.ndarray]  # {"train": idx, "val": idx, "test": idx}
    stats: NormalizationStats
    meta: Dict[str, str]
    isolation_hours: int


def prepare_dataset(
    raw: Dict[str, np.ndarray],
    meta: Dict[str, str],
    cfg: ExperimentConfig,
) -> PreparedData:
    """Build strictly causal features, split masks, and train-only normalization statistics."""
    time_h = raw["time"].astype("datetime64[h]")
    T = len(time_h)
    codes = raw["codes"].astype(str)
    lat = raw["lat"].astype(np.float32)
    lon = raw["lon"].astype(np.float32)
    mlat = raw["mlat"].astype(np.float32)
    mlon = raw["mlon"].astype(np.float32)
    N = len(codes)

    B = raw["B"].astype(np.float64)  # (T, N, 3) -> X, Y, Z in float64 to avoid cancellation at ~50,000 nT
    dst = raw["dst"].astype(np.float32)
    bz = raw["bz"].astype(np.float32)
    speed = raw["speed"].astype(np.float32)
    density = raw["density"].astype(np.float32)
    pressure = raw["pressure"].astype(np.float32)

    X, Y, Z = B[:, :, 0], B[:, :, 1], B[:, :, 2]
    H = np.sqrt(np.square(X) + np.square(Y))  # float64, NaN if X or Y is NaN

    # Strictly causal 1h differences: diff[t] = arr[t] - arr[t-1]
    def _diff1_f64(a: np.ndarray) -> np.ndarray:
        d = np.full_like(a, np.nan, dtype=np.float64)
        d[1:] = a[1:] - a[:-1]
        return d

    def _diff1_f32(a: np.ndarray) -> np.ndarray:
        d = np.full_like(a, np.nan, dtype=np.float32)
        d[1:] = a[1:] - a[:-1]
        return d

    dX = _diff1_f64(X).astype(np.float32)
    dY = _diff1_f64(Y).astype(np.float32)
    dZ = _diff1_f64(Z).astype(np.float32)
    dH = _diff1_f64(H).astype(np.float32)

    # Strictly causal rolling median baseline (uses only <= t), computed in float64
    def _causal_med_f64(arr: np.ndarray) -> np.ndarray:
        return pd.DataFrame(arr).rolling(
            window=cfg.baseline_window, min_periods=cfg.baseline_min_periods
        ).median().to_numpy(dtype=np.float64)

    X_base = _causal_med_f64(X)
    Y_base = _causal_med_f64(Y)
    Z_base = _causal_med_f64(Z)
    H_base = _causal_med_f64(H)

    X_anom = (X - X_base).astype(np.float32)
    Y_anom = (Y - Y_base).astype(np.float32)
    Z_anom = (Z - Z_base).astype(np.float32)
    H_anom = (H - H_base).astype(np.float32)

    # Valid mask for station magnetic measurement at hour s
    valid_B = (np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)).astype(np.float32)
    sin_mlt, cos_mlt = compute_mlt_sin_cos(time_h, mlon)
    mlat_norm = np.broadcast_to((mlat / 90.0)[None, :], (T, N)).astype(np.float32)

    # Solar wind southward coupling functions (strictly pointwise at hour s)
    bs = np.where(np.isfinite(bz), np.maximum(0.0, -bz), np.nan).astype(np.float32)
    ey = np.where(np.isfinite(speed) & np.isfinite(bs), speed * bs * 1e-3, np.nan).astype(np.float32)
    sqrt_p = np.where(np.isfinite(pressure), np.sqrt(np.maximum(0.0, pressure)), np.nan).astype(np.float32)
    ddst = _diff1_f32(dst)

    # Valid masks for Dst and solar wind
    m_dst = np.isfinite(dst).astype(np.float32)
    m_bz = np.isfinite(bz).astype(np.float32)
    m_v = np.isfinite(speed).astype(np.float32)
    m_n = np.isfinite(density).astype(np.float32)
    m_p = np.isfinite(pressure).astype(np.float32)

    # Split boundary computation with strict isolation
    L_hist = cfg.history_hours
    max_h = max(cfg.horizons)
    # Every feature at s in [t - L_hist + 1 .. t] depends on at most [s - baseline_window + 1 .. s]
    # and 1h diff depends on s - 1. So total causal lookback from t is:
    L_iso = max(cfg.baseline_window + L_hist, L_hist + 1)

    val_start_dt = np.datetime64(cfg.val_start, "h")
    test_start_dt = np.datetime64(cfg.test_start, "h")

    # Find integer split boundaries on actual available time array
    # If dataset covers a shorter range (e.g., synthetic unit tests), fall back gracefully to 70/15/15 split
    if time_h[0] < val_start_dt < test_start_dt <= time_h[-1]:
        val_idx0 = int(np.searchsorted(time_h, val_start_dt, side="left"))
        test_idx0 = int(np.searchsorted(time_h, test_start_dt, side="left"))
    else:
        val_idx0 = int(0.70 * T)
        test_idx0 = int(0.85 * T)

    # Valid target mask: Dst(t) and Dst(t+1..t+max_h) must ALL be finite on the true hourly grid
    valid_target = np.zeros(T, dtype=bool)
    if T > max_h:
        ok = np.isfinite(dst[: T - max_h])
        for h in cfg.horizons:
            ok = ok & np.isfinite(dst[h : T - max_h + h])
        valid_target[: T - max_h] = ok

    all_t = np.arange(T, dtype=np.int64)
    # Train: t >= L_iso - 1 AND t + max_h < val_idx0 (no target crosses val_start)
    train_mask = valid_target & (all_t >= L_iso - 1) & (all_t + max_h < val_idx0)
    # Val: t - L_iso + 1 >= val_idx0 (no input/baseline crosses from train) AND t + max_h < test_idx0
    val_mask = valid_target & (all_t >= val_idx0 + L_iso - 1) & (all_t + max_h < test_idx0)
    # Test: t - L_iso + 1 >= test_idx0 (no input/baseline crosses from val) AND t + max_h < T
    test_mask = valid_target & (all_t >= test_idx0 + L_iso - 1) & (all_t + max_h < T)

    split_indices = {
        "train": np.flatnonzero(train_mask),
        "val": np.flatnonzero(val_mask),
        "test": np.flatnonzero(test_mask),
    }

    # Compute normalization statistics strictly on the TRAIN time range [0 : val_idx0)
    tr_slice = slice(0, val_idx0)

    def _safe_mean_std(arr: np.ndarray) -> Tuple[float, float]:
        vals = arr[np.isfinite(arr)]
        if vals.size == 0:
            return 0.0, 1.0
        m = float(np.mean(vals))
        s = float(np.std(vals))
        return m, (s if s > 1e-6 else 1.0)

    node_cont_raw = [X_anom, Y_anom, Z_anom, dX, dY, dZ, H_anom, dH]
    node_means = np.zeros(len(node_cont_raw), dtype=np.float32)
    node_stds = np.ones(len(node_cont_raw), dtype=np.float32)
    node_cont_scaled = []
    for i, feat in enumerate(node_cont_raw):
        m, s = _safe_mean_std(feat[tr_slice])
        node_means[i], node_stds[i] = m, s
        # Clip extreme sensor glitches at +/- 25 sigma to keep gradients finite while preserving superstorms
        scaled = np.where(np.isfinite(feat), np.clip((feat - m) / s, -25.0, 25.0), 0.0).astype(np.float32)
        node_cont_scaled.append(scaled)

    # Assemble (T, N, 12): 8 continuous magnetic features + valid_B + mlat_norm + sin_mlt + cos_mlt
    node_features = np.stack(
        node_cont_scaled + [valid_B, mlat_norm, sin_mlt, cos_mlt],
        axis=-1,
    ).astype(np.float32)

    glob_cont_raw = [dst, ddst, bz, speed, density, pressure, bs, ey, sqrt_p]
    glob_means = np.zeros(len(glob_cont_raw), dtype=np.float32)
    glob_stds = np.ones(len(glob_cont_raw), dtype=np.float32)
    glob_cont_scaled = []
    for i, feat in enumerate(glob_cont_raw):
        m, s = _safe_mean_std(feat[tr_slice])
        glob_means[i], glob_stds[i] = m, s
        scaled = np.where(np.isfinite(feat), np.clip((feat - m) / s, -25.0, 25.0), 0.0).astype(np.float32)
        glob_cont_scaled.append(scaled)

    # Assemble (T, 14): 9 continuous global features + 5 valid masks
    global_features = np.stack(
        glob_cont_scaled + [m_dst, m_bz, m_v, m_n, m_p],
        axis=-1,
    ).astype(np.float32)

    stats = NormalizationStats(
        node_mean=node_means,
        node_std=node_stds,
        glob_mean=glob_means,
        glob_std=glob_stds,
        dst_scale=float(glob_stds[0]),
    )
    static_geo_adj = build_static_geo_base(lat, lon, cfg.geo_length_scale_km)

    return PreparedData(
        time=time_h,
        codes=codes,
        lat=lat,
        lon=lon,
        mlat=mlat,
        mlon=mlon,
        dst=dst,
        bz=bz,
        speed=speed,
        density=density,
        pressure=pressure,
        node_features=node_features,
        global_features=global_features,
        h_series=H,
        dh_series=dH,
        static_geo_adj=static_geo_adj,
        split_indices=split_indices,
        stats=stats,
        meta=meta,
        isolation_hours=L_iso,
    )


def compute_dynamic_corr_adj_batch(
    h_windows: torch.Tensor,
    min_overlap: int = 10,
    corr_threshold: float = 0.7,
    threshold_mode: str = "hard",
    corr_power: float = 1.0,
    topk: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly non-negative, finite-masked pairwise Pearson r adjacency from 12-step H/dH windows.

    Args:
        h_windows: (B, L, N) float tensor (may contain NaNs), e.g., 12 dH values from 13 consecutive points [t-12..t].
        min_overlap: minimum mutually finite steps required for an edge (i, j) (default 10).
        corr_threshold: correlation cutoff (default 0.7).
        threshold_mode: "hard" keeps r where r >= threshold (0 otherwise); "soft" uses max(0, r - threshold).
        corr_power: exponent applied to positive correlation weights.
        topk: if > 0, retain top-k strongest positive neighbors per node (symmetrized).

    Returns:
        adj: (B, N, N) non-negative symmetric float32 tensor with zero diagonal, finite everywhere.
        node_valid: (B, N) float32 binary mask (1.0 if station has >= min_overlap finite steps in window).
    """
    B, L, N = h_windows.shape
    hw64 = h_windows.to(torch.float64)
    finite = torch.isfinite(hw64)  # (B, L, N)
    counts_node = finite.sum(dim=1)     # (B, N)
    node_valid = (counts_node >= min_overlap).to(torch.float32)

    # Center each station by its own finite mean inside the 12h window (strictly causal, invariant for Pearson r)
    m = finite.to(torch.float64)
    x_raw = torch.where(finite, hw64, torch.zeros_like(hw64))
    node_mean = x_raw.sum(dim=1, keepdim=True) / torch.clamp(counts_node.unsqueeze(1).to(torch.float64), min=1.0)
    x = torch.where(finite, hw64 - node_mean, torch.zeros_like(hw64))

    # Pairwise overlap counts: (B, N, N)
    n_ij = torch.einsum("bli,blj->bij", m, m)
    valid_pair = n_ij >= float(min_overlap)
    n_safe = torch.clamp(n_ij, min=1.0)

    # Pairwise sums over mutually valid indices in float64 (zero catastrophic cancellation)
    sum_i = torch.einsum("bli,blj->bij", x, m)
    sum_j = sum_i.transpose(1, 2)
    sum_i2 = torch.einsum("bli,blj->bij", x * x, m)
    sum_j2 = sum_i2.transpose(1, 2)
    sum_ij = torch.einsum("bli,blj->bij", x, x)

    cov = sum_ij - (sum_i * sum_j) / n_safe
    var_i = torch.clamp(sum_i2 - (sum_i * sum_i) / n_safe, min=0.0)
    var_j = torch.clamp(sum_j2 - (sum_j * sum_j) / n_safe, min=0.0)
    denom = torch.sqrt(var_i * var_j)

    ok_denom = valid_pair & (denom > 1e-6)
    corr = torch.where(ok_denom, cov / torch.clamp(denom, min=1e-6), torch.zeros_like(cov))
    corr = torch.clamp(corr, -1.0, 1.0).to(torch.float32)

    # Mechanism sensitivity only. Signed and absolute graphs have the same retained pairs.
    if threshold_mode in ("absolute", "signed"):
        assert corr_power == 1.0 and topk == 0
        kept = torch.where(corr.abs() >= corr_threshold, corr, torch.zeros_like(corr))
        w = kept.abs() if threshold_mode == "absolute" else kept
    elif threshold_mode == "hard":
        w = torch.where(corr >= corr_threshold, torch.clamp(corr, min=0.0), torch.zeros_like(corr))
    elif threshold_mode == "soft":
        w = torch.clamp(corr - corr_threshold, min=0.0)
    else:
        raise ValueError(f"Unknown graph_threshold_mode: {threshold_mode}")
    if corr_power != 1.0:
        w = torch.pow(w, corr_power)

    # Zero diagonal and non-finite safety
    eye = torch.eye(N, device=h_windows.device, dtype=torch.bool).unsqueeze(0)
    w = w.masked_fill(eye, 0.0)
    w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))

    # Mask by valid nodes
    pair_node_mask = node_valid.unsqueeze(2) * node_valid.unsqueeze(1)
    w = w * pair_node_mask

    if topk > 0 and topk < N - 1:
        vals, idx = torch.topk(w, k=topk, dim=-1)
        sparse = torch.zeros_like(w)
        sparse.scatter_(-1, idx, vals)
        # Symmetrize so P A P^T stays symmetric
        w = 0.5 * (sparse + sparse.transpose(1, 2))
        w = w.masked_fill(eye, 0.0)

    return w, node_valid


def permute_adj_only(
    adj: torch.Tensor,
    node_valid: torch.Tensor,
    sample_indices: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Compute P A P^T permuting ONLY graph edges among valid stations; node features stay untouched.

    Vectorized GPU/CPU implementation: preserves exact eigenvalues, degree multiset, sparsity,
    and valid-node mask of adj, deterministic per (seed, sample_index).
    """
    B, N, _ = adj.shape
    device = adj.device
    valid = node_valid > 0.5  # (B, N)

    n_ids = torch.arange(N, device=device, dtype=torch.int64).unsqueeze(0)  # (1, N)
    s_ids = sample_indices.to(device=device, dtype=torch.int64).unsqueeze(1)  # (B, 1)

    # Deterministic per-(seed, t_idx, node_id) hash in [0, 1)
    h = (s_ids * 2654435761 + n_ids * 2246822519 + int(seed) * 3266489917 + 1013904223) & 0x7FFFFFFF
    h = ((h ^ (h >> 15)) * 2246822519) & 0x7FFFFFFF
    scores = h.to(torch.float64) / float(0x7FFFFFFF)  # (B, N) in [0, 1)

    # Order original valid positions first, invalid positions last in original order
    n_f64 = n_ids.to(torch.float64).expand(B, N)
    orig_key = torch.where(valid, n_f64, float(N) + n_f64)
    rand_key = torch.where(valid, scores, float(N) + 10.0 + n_f64)

    order_orig = torch.argsort(orig_key, dim=1)  # (B, N)
    order_rand = torch.argsort(rand_key, dim=1)  # (B, N)

    perm_t = torch.empty((B, N), dtype=torch.int64, device=device)
    perm_t.scatter_(1, order_orig, order_rand)

    # Gather A[b, perm[b, i], perm[b, j]] == (P A P^T)[b, i, j]
    row_idx = perm_t.unsqueeze(2).expand(B, N, N)
    col_idx = perm_t.unsqueeze(1).expand(B, N, N)
    return adj.gather(1, row_idx).gather(2, col_idx)


def normalize_adj_batch(
    adj: torch.Tensor,
    node_valid: torch.Tensor,
    norm: str = "sym",
    self_loop: float = 1.0,
) -> torch.Tensor:
    """Normalize (B, N, N) non-negative adjacency with controlled self-loops and valid-node masking."""
    B, N, _ = adj.shape
    eye = torch.eye(N, device=adj.device, dtype=adj.dtype).unsqueeze(0)
    # Self-loop only on valid nodes so invalid nodes remain strictly 0
    a = adj + (self_loop * eye * node_valid.unsqueeze(2))
    deg = a.abs().sum(dim=-1)  # Abs-degree, identical to sum on the original controls.
    if norm == "sym":
        deg_inv_sqrt = torch.where(deg > 1e-8, torch.pow(deg, -0.5), torch.zeros_like(deg))
        a_norm = a * deg_inv_sqrt.unsqueeze(2) * deg_inv_sqrt.unsqueeze(1)
    elif norm == "row":
        deg_inv = torch.where(deg > 1e-8, 1.0 / deg, torch.zeros_like(deg))
        a_norm = a * deg_inv.unsqueeze(2)
    else:
        raise ValueError(f"Unknown graph_norm: {norm}")
    return torch.where(torch.isfinite(a_norm), a_norm, torch.zeros_like(a_norm))


def build_batch_adjacency(
    graph_mode: str,
    h_windows: torch.Tensor,
    static_geo_adj: torch.Tensor,
    sample_indices: torch.Tensor,
    cfg: ExperimentConfig,
    perm_seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build normalized adjacency A_tilde (B, N, N) and node_valid (B, N) for any graph mode."""
    adj_obs, node_valid = compute_dynamic_corr_adj_batch(
        h_windows=h_windows,
        min_overlap=cfg.graph_min_overlap,
        corr_threshold=cfg.graph_corr_threshold,
        threshold_mode=cfg.graph_threshold_mode,
        corr_power=cfg.graph_corr_power,
        topk=cfg.graph_topk,
    )
    if graph_mode == "identity":
        adj_raw = torch.zeros_like(adj_obs)
    elif graph_mode == "static_geo":
        pair_mask = node_valid.unsqueeze(2) * node_valid.unsqueeze(1)
        adj_raw = static_geo_adj.unsqueeze(0).to(h_windows.device) * pair_mask
    elif graph_mode == "dynamic_obs":
        adj_raw = adj_obs
    elif graph_mode == "dynamic_perm":
        adj_raw = permute_adj_only(adj_obs, node_valid, sample_indices, seed=perm_seed)
    else:
        raise ValueError(f"Unknown graph_mode: {graph_mode}")

    a_norm = normalize_adj_batch(adj_raw, node_valid, norm=cfg.graph_norm, self_loop=cfg.graph_self_loop)
    return a_norm, node_valid


class GeomagWindowDataset(Dataset):
    """Memory-efficient sliding window dataset storing only references to contiguous float32 arrays."""

    def __init__(self, data: PreparedData, split: str, cfg: ExperimentConfig):
        self.data = data
        self.indices = data.split_indices[split]
        self.L = cfg.history_hours
        self.horizons = np.array(cfg.horizons, dtype=np.int64)
        self.graph_signal = cfg.graph_signal

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        t = int(self.indices[i])
        s0 = t - self.L + 1
        s1 = t + 1  # inclusive of hour t

        x_node = self.data.node_features[s0:s1]      # (L, N, 12)
        x_glob = self.data.global_features[s0:s1]    # (L, 14)
        if self.graph_signal == "dH_1h":
            h_win = self.data.dh_series[s0:s1]       # (L, N), may contain NaN
        else:
            h_win = self.data.h_series[s0:s1]        # (L, N), may contain NaN

        dst_hist = self.data.dst[s0:s1]              # (L,) raw nT, may contain NaN in earlier steps
        dst_t = self.data.dst[t]                     # scalar finite
        # Fill any missing historical dst in [t-11..t-1] with dst_t for AR skip delta (strictly causal)
        dst_hist_filled = np.where(np.isfinite(dst_hist), dst_hist, dst_t).astype(np.float32)
        dst_delta_hist = (dst_hist_filled - dst_t).astype(np.float32)

        y_abs = self.data.dst[t + self.horizons].astype(np.float32)  # (3,)

        return {
            "x_node": torch.from_numpy(x_node.copy()),
            "x_glob": torch.from_numpy(x_glob.copy()),
            "h_win": torch.from_numpy(h_win.copy()),
            "dst_t": torch.tensor(dst_t, dtype=torch.float32),
            "dst_delta_hist": torch.from_numpy(dst_delta_hist),
            "y_abs": torch.from_numpy(y_abs),
            "t_idx": torch.tensor(t, dtype=torch.int64),
        }


def build_tabular_dst_sw_features(
    data: PreparedData,
    indices: np.ndarray,
    L: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build flattened Dst + Solar Wind feature matrix for Linear Ridge baseline (strictly causal)."""
    n_samples = len(indices)
    F_g = data.global_features.shape[1]
    # Flattened 12h global features + 12h summary stats (mean, min, max of continuous channels)
    X_list = np.empty((n_samples, L * F_g + 27), dtype=np.float32)
    dst_t = np.empty((n_samples,), dtype=np.float32)
    y_abs = np.empty((n_samples, 3), dtype=np.float32)
    for k, t in enumerate(indices):
        win = data.global_features[t - L + 1 : t + 1]  # (L, 14)
        cont = win[:, :9]
        summary = np.concatenate([cont.mean(axis=0), cont.min(axis=0), cont.max(axis=0)], axis=0)
        X_list[k, : L * F_g] = win.reshape(-1)
        X_list[k, L * F_g :] = summary
        dst_t[k] = data.dst[t]
        y_abs[k] = data.dst[t + np.array([1, 2, 3])]
    return X_list, dst_t, y_abs
