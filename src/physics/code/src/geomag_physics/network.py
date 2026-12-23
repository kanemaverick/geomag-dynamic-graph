"""Vectorized geomagnetic observatory correlation network construction and topology metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

DEFAULT_WINDOW = 12
DEFAULT_MIN_COMMON = 10
DEFAULT_THRESHOLDS = (0.6, 0.7, 0.8)
HIGH_MLAT_MIN = 60.0
LOW_MLAT_MAX = 40.0
VAR_EPS = 1e-12
# IGRF-13/14 centered dipole north geomagnetic pole (epoch ~2020-2025)
DIPOLE_POLE_LAT_DEG = 80.65
DIPOLE_POLE_LON_DEG = -72.68


def compute_subsolar_mlon(time: np.ndarray) -> np.ndarray:
    """Compute approximate centered-dipole magnetic longitude (deg) of the subsolar point.

    Evaluated at the midpoint of each 1-hour interval [time[t], time[t] + 1h), i.e., UT + 0.5h.
    Uses standard solar declination and centered-dipole spherical rotation with IGRF-13/14 pole.
    """
    ts = pd.to_datetime(time)
    doy = ts.dayofyear.to_numpy(dtype=np.float64)
    ut_mid = ts.hour.to_numpy(dtype=np.float64) + 0.5

    # Approximate solar declination (deg) and subsolar geographic longitude (deg E)
    dec_rad = np.deg2rad(-23.44 * np.cos(2.0 * np.pi * (doy + 10.0) / 365.25))
    lon_sun_rad = np.deg2rad((12.0 - ut_mid) * 15.0)

    # Geographic unit vector of subsolar point
    xs = np.cos(dec_rad) * np.cos(lon_sun_rad)
    ys = np.cos(dec_rad) * np.sin(lon_sun_rad)
    zs = np.sin(dec_rad)

    # Rotate into centered-dipole frame (z' = dipole pole, x' in meridian of geographic north pole)
    lat_p = np.deg2rad(DIPOLE_POLE_LAT_DEG)
    lon_p = np.deg2rad(DIPOLE_POLE_LON_DEG)
    theta_p = 0.5 * np.pi - lat_p  # colatitude of north geomagnetic pole

    # First rotate around Z by lon_p, then around Y by theta_p
    c_lp, s_lp = np.cos(lon_p), np.sin(lon_p)
    c_tp, s_tp = np.cos(theta_p), np.sin(theta_p)

    x1 = c_lp * xs + s_lp * ys
    y1 = -s_lp * xs + c_lp * ys
    z1 = zs

    # Centered dipole prime meridian passes through geographic south/north pole:
    # standard dipole longitude: mlon=0 along meridian passing through geographic south pole
    # (equivalent to rotating by -theta_p vs +theta_p; both yield identical MLT differences
    # as long as mlon uses the same convention).
    xm = c_tp * x1 - s_tp * z1
    ym = y1
    mlon_sun_deg = np.rad2deg(np.arctan2(ym, xm)) % 360.0
    return mlon_sun_deg


def infer_mlon_zero_offset(lat: np.ndarray, lon: np.ndarray, mlon: np.ndarray) -> float:
    """Estimate constant longitude zero-point offset (deg) between dataset mlon and standard dipole frame.

    Returns median circular difference (dataset_mlon - computed_dipole_mlon) in [-180, 180).
    This guarantees MLT alignment even if the dataset uses a rotated dipole prime meridian (e.g., AACGM vs CD).
    """
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(mlon)
    if int(ok.sum()) < 3:
        return 0.0
    lat_r = np.deg2rad(lat[ok])
    lon_r = np.deg2rad(lon[ok])
    xs = np.cos(lat_r) * np.cos(lon_r)
    ys = np.cos(lat_r) * np.sin(lon_r)
    zs = np.sin(lat_r)

    lat_p = np.deg2rad(DIPOLE_POLE_LAT_DEG)
    lon_p = np.deg2rad(DIPOLE_POLE_LON_DEG)
    theta_p = 0.5 * np.pi - lat_p
    c_lp, s_lp = np.cos(lon_p), np.sin(lon_p)
    c_tp, s_tp = np.cos(theta_p), np.sin(theta_p)

    x1 = c_lp * xs + s_lp * ys
    y1 = -s_lp * xs + c_lp * ys
    xm = c_tp * x1 - s_tp * zs
    ym = y1
    cd_mlon = np.rad2deg(np.arctan2(ym, xm)) % 360.0

    diff = ((mlon[ok] - cd_mlon + 180.0) % 360.0) - 180.0
    return float(np.median(diff))


def compute_mlt_hours(
    mlon: np.ndarray,
    subsolar_mlon_deg: float,
    mlon_offset_deg: float = 0.0,
) -> np.ndarray:
    """Compute Magnetic Local Time (hours in [0, 24)) for each station at a given subsolar mlon."""
    adj_subsolar = (subsolar_mlon_deg + mlon_offset_deg) % 360.0
    mlt = (12.0 + (mlon - adj_subsolar) / 15.0) % 24.0
    return np.where(np.isfinite(mlon), mlt, np.nan)


@dataclass(frozen=True)
class WindowCorrelationResult:
    """Exact pairwise-deleted correlation matrix on a single rolling window."""

    active_idx: np.ndarray  # indices into original N stations
    corr: np.ndarray  # (N_act, N_act) Pearson r on valid pairs, NaN otherwise
    valid_pair: np.ndarray  # (N_act, N_act) bool symmetric, diagonal False
    n_common: np.ndarray  # (N_act, N_act) int count of common valid hours
    dh_rms_median: float  # median across active stations of 12h std(dH)
    dh_abs_mean: float  # mean across active stations of 12h mean(|dH|)
    cm_evr: float  # variance fraction explained by instantaneous spatial mean mode


def compute_window_correlation(
    window_dH: np.ndarray,
    min_common: int = DEFAULT_MIN_COMMON,
    var_eps: float = VAR_EPS,
) -> WindowCorrelationResult:
    """Compute exact pairwise-deleted Pearson correlation matrix for a (W, N) window.

    Active stations are those with >= min_common finite observations and population
    variance > var_eps within the window. Each station pair (i, j) is evaluable iff
    it has >= min_common *common* finite observations and both stations have population
    variance > var_eps on their common finite subset.
    """
    if window_dH.ndim != 2:
        raise ValueError(f"Expected 2D window (W, N), got {window_dH.shape}")
    w_len, _ = window_dH.shape
    if w_len < min_common:
        raise ValueError(f"Window length {w_len} < min_common {min_common}")

    finite = np.isfinite(window_dH)
    counts = finite.sum(axis=0)
    safe = np.where(finite, window_dH, 0.0)

    # Station-wise own means and variances over their finite entries
    has_data = counts > 0
    means = np.zeros(window_dH.shape[1], dtype=np.float64)
    means[has_data] = safe[:, has_data].sum(axis=0) / counts[has_data]

    centered_all = np.where(finite, window_dH - means[None, :], 0.0)
    vars_own = np.zeros(window_dH.shape[1], dtype=np.float64)
    vars_own[has_data] = (centered_all[:, has_data] ** 2).sum(axis=0) / counts[has_data]

    active_mask = (counts >= min_common) & (vars_own > var_eps)
    active_idx = np.flatnonzero(active_mask)
    n_act = active_idx.size

    if n_act == 0:
        empty_f = np.empty((0, 0), dtype=np.float64)
        empty_b = np.empty((0, 0), dtype=bool)
        empty_i = np.empty((0, 0), dtype=np.int32)
        return WindowCorrelationResult(
            active_idx=active_idx,
            corr=empty_f,
            valid_pair=empty_b,
            n_common=empty_i,
            dh_rms_median=np.nan,
            dh_abs_mean=np.nan,
            cm_evr=np.nan,
        )

    W_act = window_dH[:, active_idx]
    M_act = finite[:, active_idx]
    Xc = centered_all[:, active_idx]  # shifted by station own mean for numerical stability
    Mf = M_act.astype(np.float64)

    # Amplitude and global common-mode variance diagnostics
    stds_act = np.sqrt(vars_own[active_idx])
    dh_rms_median = float(np.median(stds_act))
    dh_abs_mean = float(np.mean(np.where(M_act, np.abs(W_act), 0.0).sum(axis=0) / counts[active_idx]))

    # Spatial mean time series over active stations at each hour in the window
    row_cnt = M_act.sum(axis=1)
    row_ok = row_cnt >= 2
    if int(row_ok.sum()) >= min_common:
        spatial_mean = np.where(M_act[row_ok], W_act[row_ok], 0.0).sum(axis=1) / row_cnt[row_ok]
        var_cm = float(np.var(spatial_mean))
        mean_station_var = float(np.mean(vars_own[active_idx]))
        cm_evr = var_cm / mean_station_var if mean_station_var > var_eps else np.nan
    else:
        cm_evr = np.nan

    # Exact pairwise-deleted sums via matrix multiplication
    n_ij_f = np.rint(Mf.T @ Mf)
    n_ij = n_ij_f.astype(np.int32)
    Sx = Xc.T @ Mf
    Sy = Sx.T
    Sxx = (Xc * Xc).T @ Mf
    Syy = Sxx.T
    Sxy = Xc.T @ Xc

    enough = n_ij >= min_common
    safe_n = np.where(enough, n_ij_f, 1.0)

    ssx = Sxx - (Sx * Sx) / safe_n
    ssy = Syy - (Sy * Sy) / safe_n
    sxy = Sxy - (Sx * Sy) / safe_n

    var_x = ssx / safe_n
    var_y = ssy / safe_n

    valid_pair = enough & (var_x > var_eps) & (var_y > var_eps)
    np.fill_diagonal(valid_pair, False)

    denom = np.sqrt(np.maximum(ssx * ssy, 1e-300))
    corr = np.where(valid_pair, np.clip(sxy / denom, -1.0, 1.0), np.nan)

    return WindowCorrelationResult(
        active_idx=active_idx,
        corr=corr,
        valid_pair=valid_pair,
        n_common=n_ij,
        dh_rms_median=dh_rms_median,
        dh_abs_mean=dh_abs_mean,
        cm_evr=cm_evr,
    )


def compute_window_correlation_leave_one_peak_out(
    window_dH: np.ndarray,
    min_common: int = 9,
    var_eps: float = VAR_EPS,
) -> tuple[WindowCorrelationResult, int, float]:
    """Leave-one-peak-hour-out mechanism check on a 12-hour (W, N) window.

    On the common time axis, identifies the single hour s* with the largest network-wide
    median(|dH[s, :]|) across finite stations, removes hour s* (leaving W-1 = 11 hours),
    and recomputes exact pairwise-deleted Pearson correlations requiring >= min_common (9)
    common valid hours and non-zero variance.

    Returns (WindowCorrelationResult, dropped_rel_hour_idx, dropped_median_abs_dh).
    """
    if window_dH.ndim != 2 or window_dH.shape[0] < min_common + 1:
        raise ValueError(f"Expected 2D window with >= {min_common + 1} rows, got {window_dH.shape}")
    w_len = window_dH.shape[0]
    row_meds = np.full(w_len, -np.inf, dtype=np.float64)
    for s in range(w_len):
        v = window_dH[s]
        ok = np.isfinite(v)
        if np.any(ok):
            row_meds[s] = float(np.median(np.abs(v[ok])))
    if not np.any(np.isfinite(row_meds)):
        drop_s = w_len - 1
        drop_val = np.nan
    else:
        drop_s = int(np.argmax(row_meds))
        drop_val = float(row_meds[drop_s])
    keep = np.arange(w_len) != drop_s
    sub_win = window_dH[keep]
    wres = compute_window_correlation(sub_win, min_common=min_common, var_eps=var_eps)
    return wres, drop_s, drop_val


def compute_topology_from_corr(
    wres: WindowCorrelationResult,
    mlat: np.ndarray,
    threshold: float = 0.7,
    high_mlat_min: float = HIGH_MLAT_MIN,
    low_mlat_max: float = LOW_MLAT_MAX,
    mlt_hours: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute dynamic-denominator topology metrics from a window correlation result.

    Includes:
    - Overall mean degree, edge density, global transitivity, mean local clustering, LCC fraction
    - Cross-latitude High (|MLAT|>=60) <-> Low (|MLAT|<40) edge fraction and normalized density
    - Fallback cross-latitude High (|MLAT|>=60) <-> Rest (|MLAT|<60) edge fraction and normalized density
    - Fixed-bin equal-weight Nightside High-Latitude (|MLAT|>=60 & MLT in [18, 6)) subgraph density
      and Dayside High-Latitude (|MLAT|>=60 & MLT in [6, 18)) subgraph density (NaN if no valid pairs)
    """
    n_act = int(wres.active_idx.size)
    if n_act == 0:
        return {
            "n_active": 0,
            "n_high": 0,
            "n_low": 0,
            "n_possible_edges": 0,
            "n_edges": 0,
            "n_possible_hl": 0,
            "n_edges_hl": 0,
            "n_possible_hrest": 0,
            "n_edges_hrest": 0,
            "n_night_high": 0,
            "n_possible_night_high": 0,
            "n_edges_night_high": 0,
            "mean_degree": np.nan,
            "edge_density": np.nan,
            "global_transitivity": np.nan,
            "mean_clustering": np.nan,
            "lcc_fraction": np.nan,
            "cross_lat_edge_frac": np.nan,
            "cross_lat_norm_density": np.nan,
            "high_rest_edge_frac": np.nan,
            "high_rest_norm_density": np.nan,
            "nightside_high_density": np.nan,
            "dayside_high_density": np.nan,
            "density_hh": np.nan,
            "density_ll": np.nan,
            "cross_lat_enrichment": np.nan,
            "mean_valid_corr": np.nan,
        }

    mlat_act = mlat[wres.active_idx]
    abs_mlat = np.abs(mlat_act)
    is_high = np.isfinite(abs_mlat) & (abs_mlat >= high_mlat_min)
    is_low = np.isfinite(abs_mlat) & (abs_mlat < low_mlat_max)
    is_rest = np.isfinite(abs_mlat) & (abs_mlat < high_mlat_min)

    n_high = int(is_high.sum())
    n_low = int(is_low.sum())

    vp = wres.valid_pair
    adj = vp & (wres.corr >= threshold)

    n_poss = int(vp.sum() // 2)
    n_edges = int(adj.sum() // 2)

    mean_degree = (2.0 * n_edges / n_act) if n_act >= 2 else np.nan
    edge_density = (n_edges / n_poss) if n_poss > 0 else np.nan

    # Mean valid pairwise correlation (threshold-free diagnostic)
    if n_poss > 0:
        iu = np.triu_indices(n_act, k=1)
        vp_u = vp[iu]
        mean_valid_corr = float(np.mean(wres.corr[iu][vp_u]))
    else:
        mean_valid_corr = np.nan

    # Transitivity and mean local clustering
    if n_act >= 3:
        A = adj.astype(np.float64)
        deg = A.sum(axis=1)
        deg_pairs = deg * (deg - 1.0)
        A2 = A @ A
        tri_twice = (A2 * A).sum(axis=1)  # 2 * edges among neighbors of i

        local_c = np.zeros(n_act, dtype=np.float64)
        has_wedge = deg_pairs > 0
        local_c[has_wedge] = tri_twice[has_wedge] / deg_pairs[has_wedge]
        mean_clustering = float(np.mean(local_c))

        total_wedges_twice = float(deg_pairs.sum())
        global_transitivity = (
            float(tri_twice.sum() / total_wedges_twice) if total_wedges_twice > 0 else 0.0
        )
    else:
        mean_clustering = np.nan
        global_transitivity = np.nan

    # Largest connected component fraction
    _, labels = connected_components(csr_matrix(adj), directed=False, return_labels=True)
    lcc_size = int(np.bincount(labels).max())
    lcc_fraction = float(lcc_size / n_act)

    # Cross-latitude (High |MLAT|>=60 <-> Low |MLAT|<40)
    hl_mask = np.outer(is_high, is_low)
    n_poss_hl = int((vp & hl_mask).sum())
    n_edges_hl = int((adj & hl_mask).sum())
    cross_lat_edge_frac = (n_edges_hl / n_edges) if n_edges > 0 else np.nan
    cross_lat_norm_density = (n_edges_hl / n_poss_hl) if n_poss_hl > 0 else np.nan

    # Fallback cross-latitude (High |MLAT|>=60 <-> Rest |MLAT|<60)
    hrest_mask = np.outer(is_high, is_rest)
    n_poss_hrest = int((vp & hrest_mask).sum())
    n_edges_hrest = int((adj & hrest_mask).sum())
    high_rest_edge_frac = (n_edges_hrest / n_edges) if n_edges > 0 else np.nan
    high_rest_norm_density = (n_edges_hrest / n_poss_hrest) if n_poss_hrest > 0 else np.nan

    # Nightside & Dayside High-Latitude fixed-bin equal-weight subgraph density
    if mlt_hours is not None:
        mlt_act = mlt_hours[wres.active_idx]
        is_night = np.isfinite(mlt_act) & ((mlt_act >= 18.0) | (mlt_act < 6.0))
        is_day = np.isfinite(mlt_act) & (mlt_act >= 6.0) & (mlt_act < 18.0)
        is_night_high = is_high & is_night
        is_day_high = is_high & is_day

        n_night_high = int(is_night_high.sum())
        nh_mask = np.outer(is_night_high, is_night_high)
        n_poss_nh = int((vp & nh_mask).sum() // 2)
        n_edges_nh = int((adj & nh_mask).sum() // 2)
        nightside_high_density = (n_edges_nh / n_poss_nh) if n_poss_nh > 0 else np.nan

        dh_mask = np.outer(is_day_high, is_day_high)
        n_poss_dh = int((vp & dh_mask).sum() // 2)
        n_edges_dh = int((adj & dh_mask).sum() // 2)
        dayside_high_density = (n_edges_dh / n_poss_dh) if n_poss_dh > 0 else np.nan
    else:
        n_night_high = 0
        n_poss_nh = 0
        n_edges_nh = 0
        nightside_high_density = np.nan
        dayside_high_density = np.nan

    # Within-band densities
    hh_mask = np.outer(is_high, is_high)
    ll_mask = np.outer(is_low, is_low)
    n_poss_hh = int((vp & hh_mask).sum() // 2)
    n_edges_hh = int((adj & hh_mask).sum() // 2)
    n_poss_ll = int((vp & ll_mask).sum() // 2)
    n_edges_ll = int((adj & ll_mask).sum() // 2)
    density_hh = (n_edges_hh / n_poss_hh) if n_poss_hh > 0 else np.nan
    density_ll = (n_edges_ll / n_poss_ll) if n_poss_ll > 0 else np.nan

    cross_lat_enrichment = (
        (cross_lat_norm_density / edge_density)
        if (np.isfinite(cross_lat_norm_density) and np.isfinite(edge_density) and edge_density > 0)
        else np.nan
    )

    return {
        "n_active": n_act,
        "n_high": n_high,
        "n_low": n_low,
        "n_possible_edges": n_poss,
        "n_edges": n_edges,
        "n_possible_hl": n_poss_hl,
        "n_edges_hl": n_edges_hl,
        "n_possible_hrest": n_poss_hrest,
        "n_edges_hrest": n_edges_hrest,
        "n_night_high": n_night_high,
        "n_possible_night_high": n_poss_nh,
        "n_edges_night_high": n_edges_nh,
        "mean_degree": mean_degree,
        "edge_density": edge_density,
        "global_transitivity": global_transitivity,
        "mean_clustering": mean_clustering,
        "lcc_fraction": lcc_fraction,
        "cross_lat_edge_frac": cross_lat_edge_frac,
        "cross_lat_norm_density": cross_lat_norm_density,
        "high_rest_edge_frac": high_rest_edge_frac,
        "high_rest_norm_density": high_rest_norm_density,
        "nightside_high_density": nightside_high_density,
        "dayside_high_density": dayside_high_density,
        "density_hh": density_hh,
        "density_ll": density_ll,
        "cross_lat_enrichment": cross_lat_enrichment,
        "mean_valid_corr": mean_valid_corr,
    }


def compute_hourly_topology_table(
    time: np.ndarray,
    dH: np.ndarray,
    mlat: np.ndarray,
    t_indices: np.ndarray | Iterable[int],
    window: int = DEFAULT_WINDOW,
    min_common: int = DEFAULT_MIN_COMMON,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    prefix: str = "",
    mlon: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute hourly network topology metrics across specified time indices and thresholds.

    Causal convention:
    - `time_start_utc`: original hourly interval start `time[t]` (covers `[t, t+1h)`).
    - `time_end_utc`: causal publication timestamp `time[t] + 1h` (end of completed hour `t`).
    - Rolling window uses 12 consecutive hourly differences `dH[t - window + 1 : t + 1]`,
      derived from 13 consecutive hourly H samples `H[t - window : t + 1]`.
    """
    indices = np.asarray(list(t_indices), dtype=np.int64)
    subsolar_mlons = compute_subsolar_mlon(time[indices]) if mlon is not None else None
    mlon_offset = (
        infer_mlon_zero_offset(lat, lon, mlon)
        if (mlon is not None and lat is not None and lon is not None)
        else 0.0
    )

    metric_keys = (
        "n_active",
        "n_high",
        "n_low",
        "n_possible_edges",
        "n_edges",
        "n_possible_hl",
        "n_edges_hl",
        "n_possible_hrest",
        "n_edges_hrest",
        "n_night_high",
        "n_possible_night_high",
        "n_edges_night_high",
        "mean_degree",
        "edge_density",
        "global_transitivity",
        "mean_clustering",
        "lcc_fraction",
        "cross_lat_edge_frac",
        "cross_lat_norm_density",
        "high_rest_edge_frac",
        "high_rest_norm_density",
        "nightside_high_density",
        "dayside_high_density",
        "density_hh",
        "density_ll",
        "cross_lat_enrichment",
        "mean_valid_corr",
    )

    rows: list[dict[str, object]] = []
    for pos, t in enumerate(indices):
        ti = int(t)
        ts_start = pd.Timestamp(np.datetime64(time[ti], "ns"), tz="UTC")
        ts_end = pd.Timestamp(np.datetime64(time[ti] + np.timedelta64(1, "h"), "ns"), tz="UTC")
        base: dict[str, object] = {
            "t_idx": ti,
            "time_start_utc": ts_start,
            "time_end_utc": ts_end,
        }
        if ti < window:  # dH[0] is NaN; first full 12-diff window (13 H samples) is at t = window
            base[f"{prefix}dh_rms_median"] = np.nan
            base[f"{prefix}dh_abs_mean"] = np.nan
            base[f"{prefix}cm_evr"] = np.nan
            for thr in thresholds:
                tag = f"{prefix}t{int(round(thr * 100)):02d}_"
                for k in metric_keys:
                    base[f"{tag}{k}"] = np.nan
            rows.append(base)
            continue

        win = dH[ti - window + 1 : ti + 1]
        wres = compute_window_correlation(win, min_common=min_common)
        base[f"{prefix}dh_rms_median"] = wres.dh_rms_median
        base[f"{prefix}dh_abs_mean"] = wres.dh_abs_mean
        base[f"{prefix}cm_evr"] = wres.cm_evr

        mlt_h = (
            compute_mlt_hours(mlon, float(subsolar_mlons[pos]), mlon_offset)
            if subsolar_mlons is not None
            else None
        )

        for thr in thresholds:
            metrics = compute_topology_from_corr(
                wres, mlat=mlat, threshold=thr, mlt_hours=mlt_h
            )
            tag = f"{prefix}t{int(round(thr * 100)):02d}_"
            for k, v in metrics.items():
                base[f"{tag}{k}"] = v
        rows.append(base)

    return pd.DataFrame(rows)


def compute_lagged_cross_correlation(
    win_lead: np.ndarray,
    win_follow: np.ndarray,
    min_common: int = DEFAULT_MIN_COMMON,
    var_eps: float = VAR_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact pairwise-deleted lagged Pearson correlation corr(lead_i, follow_j).

    Both inputs have shape (W, N). Returns (corr_matrix, valid_mask) of shape (N, N),
    where entry (i, j) measures station i leading station j.
    """
    if win_lead.shape != win_follow.shape or win_lead.ndim != 2:
        raise ValueError("win_lead and win_follow must have identical 2D shape (W, N)")

    Mx = np.isfinite(win_lead)
    My = np.isfinite(win_follow)
    cx = Mx.sum(axis=0)
    cy = My.sum(axis=0)

    sx_own = np.where(Mx, win_lead, 0.0)
    sy_own = np.where(My, win_follow, 0.0)
    mx = np.divide(sx_own.sum(axis=0), cx, out=np.zeros_like(cx, dtype=np.float64), where=cx > 0)
    my = np.divide(sy_own.sum(axis=0), cy, out=np.zeros_like(cy, dtype=np.float64), where=cy > 0)

    Xc = np.where(Mx, win_lead - mx[None, :], 0.0)
    Yc = np.where(My, win_follow - my[None, :], 0.0)
    Mxf = Mx.astype(np.float64)
    Myf = My.astype(np.float64)

    n_ij_f = np.rint(Mxf.T @ Myf)
    n_ij = n_ij_f.astype(np.int32)
    Sx = Xc.T @ Myf
    Sy = Mxf.T @ Yc
    Sxx = (Xc * Xc).T @ Myf
    Syy = Mxf.T @ (Yc * Yc)
    Sxy = Xc.T @ Yc

    enough = n_ij >= min_common
    safe_n = np.where(enough, n_ij_f, 1.0)
    ssx = Sxx - (Sx * Sx) / safe_n
    ssy = Syy - (Sy * Sy) / safe_n
    sxy = Sxy - (Sx * Sy) / safe_n

    valid = enough & ((ssx / safe_n) > var_eps) & ((ssy / safe_n) > var_eps)
    np.fill_diagonal(valid, False)

    denom = np.sqrt(np.maximum(ssx * ssy, 1e-300))
    corr = np.where(valid, np.clip(sxy / denom, -1.0, 1.0), np.nan)
    return corr, valid


def compute_directed_lag_table(
    time: np.ndarray,
    dH: np.ndarray,
    mlat: np.ndarray,
    t_indices: np.ndarray | Iterable[int],
    lags: tuple[int, ...] = (1, 2),
    window: int = DEFAULT_WINDOW,
    min_common: int = DEFAULT_MIN_COMMON,
    thresholds: tuple[float, ...] = (0.5, 0.7),
    prefix: str = "",
) -> pd.DataFrame:
    """Compute 1-2h directed lag diagnostics between High (|MLAT|>=60) and Low (|MLAT|<40).

    NOTE: This is strictly a statistical temporal-precedence diagnostic on hourly dH,
    NOT a test of physical energy transfer or causal directionality.
    """
    abs_mlat = np.abs(mlat)
    is_high = np.isfinite(abs_mlat) & (abs_mlat >= HIGH_MLAT_MIN)
    is_low = np.isfinite(abs_mlat) & (abs_mlat < LOW_MLAT_MAX)
    hl_mask = np.outer(is_high, is_low)
    lh_mask = np.outer(is_low, is_high)

    indices = np.asarray(list(t_indices), dtype=np.int64)
    rows: list[dict[str, object]] = []

    for t in indices:
        ti = int(t)
        ts_start = pd.Timestamp(np.datetime64(time[ti], "ns"), tz="UTC")
        ts_end = pd.Timestamp(np.datetime64(time[ti] + np.timedelta64(1, "h"), "ns"), tz="UTC")
        row: dict[str, object] = {
            "t_idx": ti,
            "time_start_utc": ts_start,
            "time_end_utc": ts_end,
        }
        for lag in lags:
            ltag = f"{prefix}lag{lag}_"
            if ti < window + lag:
                row[f"{ltag}n_poss_h2l"] = 0
                row[f"{ltag}n_poss_l2h"] = 0
                row[f"{ltag}mean_r_h2l"] = np.nan
                row[f"{ltag}mean_r_l2h"] = np.nan
                row[f"{ltag}asym_mean_r"] = np.nan
                for thr in thresholds:
                    tt = f"t{int(round(thr * 100)):02d}"
                    row[f"{ltag}dens_h2l_{tt}"] = np.nan
                    row[f"{ltag}dens_l2h_{tt}"] = np.nan
                    row[f"{ltag}asym_dens_{tt}"] = np.nan
                continue

            win_follow = dH[ti - window + 1 : ti + 1]
            win_lead = dH[ti - window + 1 - lag : ti + 1 - lag]
            corr, valid = compute_lagged_cross_correlation(
                win_lead, win_follow, min_common=min_common
            )

            v_h2l = valid & hl_mask
            v_l2h = valid & lh_mask
            n_h2l = int(v_h2l.sum())
            n_l2h = int(v_l2h.sum())
            row[f"{ltag}n_poss_h2l"] = n_h2l
            row[f"{ltag}n_poss_l2h"] = n_l2h

            mr_h2l = float(np.mean(corr[v_h2l])) if n_h2l > 0 else np.nan
            mr_l2h = float(np.mean(corr[v_l2h])) if n_l2h > 0 else np.nan
            row[f"{ltag}mean_r_h2l"] = mr_h2l
            row[f"{ltag}mean_r_l2h"] = mr_l2h
            row[f"{ltag}asym_mean_r"] = (
                mr_h2l - mr_l2h if (np.isfinite(mr_h2l) and np.isfinite(mr_l2h)) else np.nan
            )

            for thr in thresholds:
                tt = f"t{int(round(thr * 100)):02d}"
                d_h2l = float((v_h2l & (corr >= thr)).sum() / n_h2l) if n_h2l > 0 else np.nan
                d_l2h = float((v_l2h & (corr >= thr)).sum() / n_l2h) if n_l2h > 0 else np.nan
                row[f"{ltag}dens_h2l_{tt}"] = d_h2l
                row[f"{ltag}dens_l2h_{tt}"] = d_l2h
                row[f"{ltag}asym_dens_{tt}"] = (
                    d_h2l - d_l2h if (np.isfinite(d_h2l) and np.isfinite(d_l2h)) else np.nan
                )
        rows.append(row)

    return pd.DataFrame(rows)
