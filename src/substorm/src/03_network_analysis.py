"""Causal 30-min trailing correlation network analysis, cluster bootstrap DiD, and sensitivities.

Methodology:
- Signal: H(t) = sqrt(X(t)^2 + Y(t)^2) [nT] from WDC Edinburgh minute means (no gap filling).
- Primary differenced series: dH(t) = H(t) - H(t-1 min) [nT/min], strictly causal backward diff.
- Causal trailing 30-min window ending at completed UTC minute t: samples [t-29, ..., t].
- Pairwise-complete Pearson correlation r_ij(t) computed ONLY among active stations (>=25 valid
  minutes in [t-29, t]) and valid pairs (>=25 simultaneous valid minutes & non-zero variance).
- Effective edge density D(t) = (# valid pairs with r_ij >= thr) / (# valid pairs), requiring
  >=10 active stations and >=45 valid pairs at time t (otherwise NaN).
- Primary estimand: Matched Difference-in-Differences (DiD) for Pre [-15,-5] and Post [+5,+15]
  relative to past Baseline [-55,-35], with 2,000-resample event-date clustered bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import (
    BASELINE_WINDOW,
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    DEFAULT_WORK_ROOT,
    EQUINOX_MONTHS,
    LAG_MAX,
    LAG_MIN,
    LATE_POST_WINDOW,
    MIN_VALID_MINUTES,
    MIN_VALID_PAIRS,
    MIN_VALID_STATIONS,
    POST_WINDOW,
    PRE_WINDOW,
    PRIMARY_THRESHOLD,
    SENSITIVITY_THRESHOLDS,
    STRICT_POST_WINDOW,
    STUDY_YEAR,
    WINDOW_LEN,
)


def compute_pairwise_corr_window(
    mat: np.ndarray,
    min_valid: int = MIN_VALID_MINUTES,
    min_stations: int = MIN_VALID_STATIONS,
    min_pairs: int = MIN_VALID_PAIRS,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Exact pairwise-complete Pearson r matrix for a (W, S) window with NaNs.

    Uses column-mean centering before zero-filling NaNs to eliminate catastrophic
    cancellation even on ~20,000 nT level-H signals.
    Returns (r_mat, valid_pair_upper_mask, n_active_stations, n_valid_pairs).
    """
    n_s = mat.shape[1]
    finite = np.isfinite(mat)
    st_counts = finite.sum(axis=0)
    active = st_counts >= min_valid
    n_active = int(active.sum())
    if n_active < min_stations:
        return np.full((n_s, n_s), np.nan), np.zeros((n_s, n_s), dtype=bool), n_active, 0

    # Restrict computations to full matrix but zero out inactive stations
    M = (finite & active[None, :]).astype(np.float64)
    # Safe column mean for active stations
    col_sum = np.where(M > 0, mat, 0.0).sum(axis=0)
    col_cnt = np.maximum(M.sum(axis=0), 1.0)
    col_mean = col_sum / col_cnt
    Z = np.where(M > 0, mat - col_mean[None, :], 0.0)

    N = M.T @ M                       # common valid count per pair
    Sx = Z.T @ M                      # sum of z_i over common valid minutes
    Sy = Sx.T                         # sum of z_j over common valid minutes
    Sxx = (Z * Z).T @ M
    Syy = Sxx.T
    Sxy = Z.T @ Z

    with np.errstate(divide="ignore", invalid="ignore"):
        cov = Sxy - (Sx * Sy) / N
        vx = Sxx - (Sx * Sx) / N
        vy = Syy - (Sy * Sy) / N
        denom = np.sqrt(vx * vy)
        r = cov / denom

    triu = np.triu(np.ones((n_s, n_s), dtype=bool), k=1)
    valid_pair = (
        triu
        & (N >= min_valid)
        & (vx > 1e-12)
        & (vy > 1e-12)
        & np.isfinite(r)
    )
    r = np.clip(r, -1.0, 1.0)
    n_valid_pairs = int(valid_pair.sum())
    if n_valid_pairs < min_pairs:
        return np.full((n_s, n_s), np.nan), np.zeros((n_s, n_s), dtype=bool), n_active, n_valid_pairs
    return r, valid_pair, n_active, n_valid_pairs


def evaluate_epoch_series(
    series: np.ndarray,
    center_indices: np.ndarray,
    lags: np.ndarray,
    thresholds: List[float],
    pair_group_masks: Dict[str, np.ndarray],
    centered: bool = False,
    station_subset_mask: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Compute effective edge density curves over all lags for a batch of epoch centers.

    When centered=False (PRIMARY CAUSAL): window at lag tau is [t - 29, t] inclusive (length 30).
    When centered=True (DIAGNOSTIC ONLY): window at lag tau is [t - 15, t + 14] inclusive (length 30).
    """
    n_ev = len(center_indices)
    n_lags = len(lags)
    out: Dict[str, np.ndarray] = {
        "n_active_stations": np.zeros((n_ev, n_lags), dtype=np.int16),
        "n_valid_pairs": np.zeros((n_ev, n_lags), dtype=np.int16),
        "mean_r": np.full((n_ev, n_lags), np.nan, dtype=np.float64),
        "abs_thr_0.7": np.full((n_ev, n_lags), np.nan, dtype=np.float64),
    }
    for thr in thresholds:
        out[f"thr_{thr:.1f}"] = np.full((n_ev, n_lags), np.nan, dtype=np.float64)
    for gname in pair_group_masks:
        out[f"band_{gname}"] = np.full((n_ev, n_lags), np.nan, dtype=np.float64)

    n_total = series.shape[0]
    for e_i, c_idx in enumerate(center_indices):
        c = int(c_idx)
        for l_i, lag in enumerate(lags):
            t = c + int(lag)
            if not centered:
                lo = t - (WINDOW_LEN - 1)
                hi = t + 1
            else:
                lo = t - (WINDOW_LEN // 2)
                hi = lo + WINDOW_LEN
            if lo < 0 or hi > n_total:
                continue
            win = series[lo:hi, :]
            if station_subset_mask is not None:
                # Mask stations not in fixed subset
                win = win[:, station_subset_mask[e_i]]

            r_mat, valid_pair, n_act, n_vp = compute_pairwise_corr_window(win)
            out["n_active_stations"][e_i, l_i] = n_act
            out["n_valid_pairs"][e_i, l_i] = n_vp
            if n_vp < MIN_VALID_PAIRS:
                continue

            r_vals = r_mat[valid_pair]
            out["mean_r"][e_i, l_i] = float(np.mean(r_vals))
            out["abs_thr_0.7"][e_i, l_i] = float(np.mean(np.abs(r_vals) >= PRIMARY_THRESHOLD))
            for thr in thresholds:
                out[f"thr_{thr:.1f}"][e_i, l_i] = float(np.mean(r_vals >= thr))

            if station_subset_mask is None:
                for gname, gmask in pair_group_masks.items():
                    vp_g = valid_pair & gmask
                    cnt_g = int(vp_g.sum())
                    if cnt_g >= 5:
                        out[f"band_{gname}"][e_i, l_i] = float(np.mean(r_mat[vp_g] >= PRIMARY_THRESHOLD))

    return out


def window_mean(curve: np.ndarray, lags: np.ndarray, w: Tuple[int, int], min_frac: float = 0.8) -> np.ndarray:
    """Mean density across inclusive lag window [w[0], w[1]], requiring >=min_frac finite lags."""
    sel = (lags >= w[0]) & (lags <= w[1])
    sub = curve[:, sel]
    n_req = int(np.ceil(min_frac * sub.shape[1]))
    cnt = np.sum(np.isfinite(sub), axis=1)
    with np.errstate(invalid="ignore"):
        avg = np.nanmean(sub, axis=1)
    avg[cnt < n_req] = np.nan
    return avg


def cluster_bootstrap_mean(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    n_reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Event-date clustered bootstrap for the sample mean (and median) of valid observations."""
    ok = np.isfinite(values)
    v = values[ok]
    cl = cluster_ids[ok]
    n_obs = int(len(v))
    if n_obs == 0:
        return {
            "n_events": 0, "n_clusters": 0, "mean": np.nan, "median": np.nan,
            "boot_se": np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "p_two_sided": np.nan,
        }

    uniq_clusters, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_clusters)
    # Pre-aggregate per-cluster sum and count for ultra-fast exact cluster resampling
    cl_sum = np.bincount(inv, weights=v, minlength=n_cl)
    cl_cnt = np.bincount(inv, minlength=n_cl).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_reps, n_cl))
    boot_means = cl_sum[idx].sum(axis=1) / cl_cnt[idx].sum(axis=1)

    est = float(np.mean(v))
    med = float(np.median(v))
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    se = float(np.std(boot_means, ddof=1))
    # Two-sided cluster-bootstrap p-value testing H0: mean == 0
    p_lo = float(np.mean(boot_means <= 0.0))
    p_hi = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_lo, p_hi))
    # Ensure minimum non-zero resolution is documented as < 1/B when 0
    return {
        "n_events": n_obs,
        "n_clusters": int(n_cl),
        "mean": round(est, 6),
        "median": round(med, 6),
        "boot_se": round(se, 6),
        "ci95_lo": round(float(ci_lo), 6),
        "ci95_hi": round(float(ci_hi), 6),
        "p_two_sided": round(p_two, 6),
    }


def cluster_bootstrap_curve(
    mat: np.ndarray,
    cluster_ids: np.ndarray,
    n_reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized event-date clustered bootstrap across all 121 lags simultaneously."""
    n_ev, n_lags = mat.shape
    uniq_cl, inv = np.unique(cluster_ids, return_inverse=True)
    n_cl = len(uniq_cl)

    finite = np.isfinite(mat)
    mat0 = np.where(finite, mat, 0.0)
    cl_sum = np.zeros((n_cl, n_lags), dtype=np.float64)
    cl_cnt = np.zeros((n_cl, n_lags), dtype=np.float64)
    np.add.at(cl_sum, inv, mat0)
    np.add.at(cl_cnt, inv, finite.astype(np.float64))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_reps, n_cl))
    # Compute in chunks of 400 reps to stay well below memory cap
    boot = np.empty((n_reps, n_lags), dtype=np.float64)
    for start in range(0, n_reps, 400):
        end = min(n_reps, start + 400)
        b_idx = idx[start:end]
        num = cl_sum[b_idx].sum(axis=1)
        den = cl_cnt[b_idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot[start:end] = num / den

    mean_curve = np.nanmean(mat, axis=0)
    ci_lo = np.nanpercentile(boot, 2.5, axis=0)
    ci_hi = np.nanpercentile(boot, 97.5, axis=0)
    n_valid = finite.sum(axis=0)
    return mean_curve, ci_lo, ci_hi, n_valid


def summarize_did_scenario(
    name: str,
    sub_curve: np.ndarray,
    ctrl_curve: np.ndarray,
    lags: np.ndarray,
    cluster_dates: np.ndarray,
    subset_mask: np.ndarray | None = None,
    seed_offset: int = 0,
) -> List[Dict]:
    """Compute baseline/pre/post/pure-post DiD summaries with 2,000 event-date cluster bootstraps."""
    if subset_mask is not None:
        sub_curve = sub_curve[subset_mask]
        ctrl_curve = ctrl_curve[subset_mask]
        cluster_dates = cluster_dates[subset_mask]

    sub_base = window_mean(sub_curve, lags, BASELINE_WINDOW)
    ctrl_base = window_mean(ctrl_curve, lags, BASELINE_WINDOW)

    rows = []
    for w_label, w_bounds, s_add in [
        ("pre_-15_-5_vs_base_-55_-35", PRE_WINDOW, 1),
        ("post_+5_+15_vs_base_-55_-35", POST_WINDOW, 2),
        ("late_post_+20_+35_vs_base_-55_-35", LATE_POST_WINDOW, 3),
        ("strict_post_+31_+45_vs_base_-55_-35", STRICT_POST_WINDOW, 4),
    ]:
        sub_w = window_mean(sub_curve, lags, w_bounds)
        ctrl_w = window_mean(ctrl_curve, lags, w_bounds)

        d_sub = sub_w - sub_base
        d_ctrl = ctrl_w - ctrl_base
        did = d_sub - d_ctrl

        # Restrict all three stats to paired events where both sub and ctrl are finite
        both_ok = np.isfinite(d_sub) & np.isfinite(d_ctrl)
        st_did = cluster_bootstrap_mean(did[both_ok], cluster_dates[both_ok], seed=BOOTSTRAP_SEED + seed_offset + s_add)
        st_sub = cluster_bootstrap_mean(d_sub[both_ok], cluster_dates[both_ok], seed=BOOTSTRAP_SEED + seed_offset + s_add + 100)
        st_ctrl = cluster_bootstrap_mean(d_ctrl[both_ok], cluster_dates[both_ok], seed=BOOTSTRAP_SEED + seed_offset + s_add + 200)

        rows.append({
            "scenario": name,
            "contrast": w_label,
            "n_events": st_did["n_events"],
            "n_event_dates": st_did["n_clusters"],
            "sub_base_mean": round(float(np.nanmean(sub_base[both_ok])), 6) if both_ok.any() else np.nan,
            "sub_target_mean": round(float(np.nanmean(sub_w[both_ok])), 6) if both_ok.any() else np.nan,
            "ctrl_base_mean": round(float(np.nanmean(ctrl_base[both_ok])), 6) if both_ok.any() else np.nan,
            "ctrl_target_mean": round(float(np.nanmean(ctrl_w[both_ok])), 6) if both_ok.any() else np.nan,
            "delta_sub_mean": st_sub["mean"],
            "delta_sub_ci95_lo": st_sub["ci95_lo"],
            "delta_sub_ci95_hi": st_sub["ci95_hi"],
            "delta_ctrl_mean": st_ctrl["mean"],
            "delta_ctrl_ci95_lo": st_ctrl["ci95_lo"],
            "delta_ctrl_ci95_hi": st_ctrl["ci95_hi"],
            "did_mean": st_did["mean"],
            "did_median": st_did["median"],
            "did_boot_se": st_did["boot_se"],
            "did_ci95_lo": st_did["ci95_lo"],
            "did_ci95_hi": st_did["ci95_hi"],
            "did_p_two_sided": st_did["p_two_sided"],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    args = parser.parse_args()

    t0 = time.time()
    work_root = args.work_root
    res_dir = work_root / "results"
    meta_dir = work_root / "metadata"
    proc_dir = work_root / "processed"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Load WDC minute-mean H matrix (525,600 x 24)
    npz = np.load(proc_dir / f"wdc_{STUDY_YEAR}_minute_H.npz", allow_pickle=False)
    station_codes = [str(s) for s in npz["station_codes"]]
    H = npz["H"].astype(np.float64)  # ~100 MB in float64, plenty under 4 GB
    # Strictly causal 1-minute backward difference: dH[t] = H[t] - H[t-1] (t=0 is NaN)
    dH = np.full_like(H, np.nan)
    dH[1:, :] = H[1:, :] - H[:-1, :]
    print(f"[03_network_analysis] Loaded H shape={H.shape}, valid dH fraction={np.mean(np.isfinite(dH)):.4f}")

    # Load station dipole latitude bands for edge-type decomposition
    st_meta = pd.read_csv(meta_dir / "station_metadata.csv").set_index("obs_code")
    bands = [str(st_meta.loc[c, "lat_band"]) for c in station_codes]
    n_st = len(station_codes)
    is_high = np.array([b.startswith("High") for b in bands])
    is_sub = np.array([b.startswith("Sub") for b in bands])
    is_mid = np.array([b.startswith("Mid") for b in bands])

    triu = np.triu(np.ones((n_st, n_st), dtype=bool), k=1)
    pair_group_masks = {
        "High_High": triu & np.outer(is_high, is_high),
        "High_Sub": triu & (np.outer(is_high, is_sub) | np.outer(is_sub, is_high)),
        "Sub_Sub": triu & np.outer(is_sub, is_sub),
        "Mid_any": triu & (is_mid[:, None] | is_mid[None, :]),
    }
    print("[03_network_analysis] Pair counts by band:", {k: int(v.sum()) for k, v in pair_group_masks.items()})

    # Load matched events & controls
    ev_df = pd.read_csv(res_dir / "events_and_controls_utc.csv")
    ev_df = ev_df[ev_df["matched"] == True].reset_index(drop=True)  # noqa: E712
    sub_idx = ev_df["onset_idx"].to_numpy(dtype=np.int64)
    ctrl_idx = ev_df["control_idx"].to_numpy(dtype=np.int64)
    cluster_dates = ev_df["event_date"].to_numpy()
    lags = np.arange(LAG_MIN, LAG_MAX + 1, dtype=np.int64)

    print(f"[03_network_analysis] Evaluating {len(ev_df)} matched substorm-control pairs across {len(lags)} lags...")

    # 1. Primary causal trailing 30-min dH networks
    sub_dH = evaluate_epoch_series(dH, sub_idx, lags, SENSITIVITY_THRESHOLDS, pair_group_masks, centered=False)
    ctrl_dH = evaluate_epoch_series(dH, ctrl_idx, lags, SENSITIVITY_THRESHOLDS, pair_group_masks, centered=False)

    # 2. Level-signal H sensitivity (causal trailing 30-min)
    sub_H = evaluate_epoch_series(H, sub_idx, lags, [PRIMARY_THRESHOLD], {}, centered=False)
    ctrl_H = evaluate_epoch_series(H, ctrl_idx, lags, [PRIMARY_THRESHOLD], {}, centered=False)

    # 3. Centered 30-min dH window diagnostic (non-causal comparison to literature smoothing)
    sub_dH_cent = evaluate_epoch_series(dH, sub_idx, lags, [PRIMARY_THRESHOLD], {}, centered=True)
    ctrl_dH_cent = evaluate_epoch_series(dH, ctrl_idx, lags, [PRIMARY_THRESHOLD], {}, centered=True)

    # 4. Fixed common complete-station-set sensitivity (stations with >=95% finite dH across [-90,+60] in BOTH sub and ctrl)
    fixed_masks = np.zeros((len(ev_df), n_st), dtype=bool)
    for e_i in range(len(ev_df)):
        s0, c0 = int(sub_idx[e_i]), int(ctrl_idx[e_i])
        ok_s = np.mean(np.isfinite(dH[s0 - 90 : s0 + 61, :]), axis=0) >= 0.95
        ok_c = np.mean(np.isfinite(dH[c0 - 90 : c0 + 61, :]), axis=0) >= 0.95
        fixed_masks[e_i] = ok_s & ok_c
    sub_dH_fixed = evaluate_epoch_series(
        dH, sub_idx, lags, [PRIMARY_THRESHOLD], {}, centered=False, station_subset_mask=fixed_masks
    )
    ctrl_dH_fixed = evaluate_epoch_series(
        dH, ctrl_idx, lags, [PRIMARY_THRESHOLD], {}, centered=False, station_subset_mask=fixed_masks
    )

    print(f"[03_network_analysis] Network computation complete in {time.time() - t0:.1f}s")

    # Build per-event table for primary scenario (dH, r>=0.7, causal)
    p_sub = sub_dH["thr_0.7"]
    p_ctrl = ctrl_dH["thr_0.7"]
    per_event = ev_df[[
        "event_id", "onset_utc_str", "event_date", "month", "ut_hour", "is_equinox_mar_sep",
        "MLT", "MLAT", "SML_change", "SML_min", "dt_since_prev_p2_h",
        "control_utc", "control_date", "control_day_gap",
    ]].copy()

    per_event["sub_mean_active_stations"] = np.round(np.mean(sub_dH["n_active_stations"], axis=1), 2)
    per_event["ctrl_mean_active_stations"] = np.round(np.mean(ctrl_dH["n_active_stations"], axis=1), 2)
    per_event["sub_min_active_stations"] = np.min(sub_dH["n_active_stations"], axis=1)
    per_event["ctrl_min_active_stations"] = np.min(ctrl_dH["n_active_stations"], axis=1)
    per_event["n_fixed_common_stations"] = fixed_masks.sum(axis=1)

    for prefix, mat in [("sub", p_sub), ("ctrl", p_ctrl)]:
        per_event[f"{prefix}_D_base_-55_-35"] = np.round(window_mean(mat, lags, BASELINE_WINDOW), 6)
        per_event[f"{prefix}_D_pre_-15_-5"] = np.round(window_mean(mat, lags, PRE_WINDOW), 6)
        per_event[f"{prefix}_D_post_+5_+15"] = np.round(window_mean(mat, lags, POST_WINDOW), 6)
        per_event[f"{prefix}_D_latepost_+20_+35"] = np.round(window_mean(mat, lags, LATE_POST_WINDOW), 6)
        per_event[f"{prefix}_D_strictpost_+31_+45"] = np.round(window_mean(mat, lags, STRICT_POST_WINDOW), 6)

    per_event["delta_sub_pre"] = np.round(per_event["sub_D_pre_-15_-5"] - per_event["sub_D_base_-55_-35"], 6)
    per_event["delta_ctrl_pre"] = np.round(per_event["ctrl_D_pre_-15_-5"] - per_event["ctrl_D_base_-55_-35"], 6)
    per_event["DiD_pre"] = np.round(per_event["delta_sub_pre"] - per_event["delta_ctrl_pre"], 6)

    per_event["delta_sub_post"] = np.round(per_event["sub_D_post_+5_+15"] - per_event["sub_D_base_-55_-35"], 6)
    per_event["delta_ctrl_post"] = np.round(per_event["ctrl_D_post_+5_+15"] - per_event["ctrl_D_base_-55_-35"], 6)
    per_event["DiD_post"] = np.round(per_event["delta_sub_post"] - per_event["delta_ctrl_post"], 6)

    per_event["DiD_latepost"] = np.round(
        (per_event["sub_D_latepost_+20_+35"] - per_event["sub_D_base_-55_-35"])
        - (per_event["ctrl_D_latepost_+20_+35"] - per_event["ctrl_D_base_-55_-35"]),
        6,
    )
    per_event["DiD_strictpost"] = np.round(
        (per_event["sub_D_strictpost_+31_+45"] - per_event["sub_D_base_-55_-35"])
        - (per_event["ctrl_D_strictpost_+31_+45"] - per_event["ctrl_D_base_-55_-35"]),
        6,
    )
    # Level-H per-event DiDs and paired (H - dH) differences on identical events
    h_sub_base = window_mean(sub_H["thr_0.7"], lags, BASELINE_WINDOW)
    h_ctrl_base = window_mean(ctrl_H["thr_0.7"], lags, BASELINE_WINDOW)
    h_did_pre = (window_mean(sub_H["thr_0.7"], lags, PRE_WINDOW) - h_sub_base) - (window_mean(ctrl_H["thr_0.7"], lags, PRE_WINDOW) - h_ctrl_base)
    h_did_post = (window_mean(sub_H["thr_0.7"], lags, POST_WINDOW) - h_sub_base) - (window_mean(ctrl_H["thr_0.7"], lags, POST_WINDOW) - h_ctrl_base)
    h_did_late = (window_mean(sub_H["thr_0.7"], lags, LATE_POST_WINDOW) - h_sub_base) - (window_mean(ctrl_H["thr_0.7"], lags, LATE_POST_WINDOW) - h_ctrl_base)
    h_did_strict = (window_mean(sub_H["thr_0.7"], lags, STRICT_POST_WINDOW) - h_sub_base) - (window_mean(ctrl_H["thr_0.7"], lags, STRICT_POST_WINDOW) - h_ctrl_base)

    per_event["DiD_pre_levelH"] = np.round(h_did_pre, 6)
    per_event["DiD_post_levelH"] = np.round(h_did_post, 6)
    per_event["DiD_latepost_levelH"] = np.round(h_did_late, 6)
    per_event["DiD_strictpost_levelH"] = np.round(h_did_strict, 6)
    per_event["DiD_H_minus_dH_pre"] = np.round(h_did_pre - per_event["DiD_pre"].to_numpy(), 6)
    per_event["DiD_H_minus_dH_post"] = np.round(h_did_post - per_event["DiD_post"].to_numpy(), 6)
    per_event["DiD_H_minus_dH_latepost"] = np.round(h_did_late - per_event["DiD_latepost"].to_numpy(), 6)
    per_event["DiD_H_minus_dH_strictpost"] = np.round(h_did_strict - per_event["DiD_strictpost"].to_numpy(), 6)
    per_event["pair_hits_sophie_star_pm90m"] = ev_df["pair_hits_sophie_star_pm90m"].to_numpy()
    per_event["pair_on_jul6_7"] = ev_df["pair_on_jul6_7"].to_numpy()
    per_event.to_csv(res_dir / "per_event_table.csv", index=False)

    # Superposed epoch curves (1-min resolution with 95% event-date cluster bootstrap bands)
    print("[03_network_analysis] Running 2,000-rep event-date cluster bootstrap for curves & grouped DiD...")
    sub_m, sub_lo, sub_hi, sub_n = cluster_bootstrap_curve(p_sub, cluster_dates, seed=BOOTSTRAP_SEED + 1)
    ctrl_m, ctrl_lo, ctrl_hi, ctrl_n = cluster_bootstrap_curve(p_ctrl, cluster_dates, seed=BOOTSTRAP_SEED + 2)
    diff_m, diff_lo, diff_hi, diff_n = cluster_bootstrap_curve(p_sub - p_ctrl, cluster_dates, seed=BOOTSTRAP_SEED + 3)

    # Level-H curves & paired Sub-Ctrl difference curves for both signals on identical axes
    h_sub_m, h_sub_lo, h_sub_hi, _ = cluster_bootstrap_curve(sub_H["thr_0.7"], cluster_dates, seed=BOOTSTRAP_SEED + 4)
    h_ctrl_m, h_ctrl_lo, h_ctrl_hi, _ = cluster_bootstrap_curve(ctrl_H["thr_0.7"], cluster_dates, seed=BOOTSTRAP_SEED + 5)
    h_diff_m, h_diff_lo, h_diff_hi, _ = cluster_bootstrap_curve(sub_H["thr_0.7"] - ctrl_H["thr_0.7"], cluster_dates, seed=BOOTSTRAP_SEED + 10)
    # Baseline-shifted Sub-Ctrl curves (showing evolution relative to [-55,-35] baseline on identical coordinates)
    sub_base_vec = window_mean(p_sub, lags, BASELINE_WINDOW)[:, None]
    ctrl_base_vec = window_mean(p_ctrl, lags, BASELINE_WINDOW)[:, None]
    did_curve_dH_m, did_curve_dH_lo, did_curve_dH_hi, _ = cluster_bootstrap_curve(
        (p_sub - sub_base_vec) - (p_ctrl - ctrl_base_vec), cluster_dates, seed=BOOTSTRAP_SEED + 11
    )
    h_sub_base_vec = window_mean(sub_H["thr_0.7"], lags, BASELINE_WINDOW)[:, None]
    h_ctrl_base_vec = window_mean(ctrl_H["thr_0.7"], lags, BASELINE_WINDOW)[:, None]
    did_curve_H_m, did_curve_H_lo, did_curve_H_hi, _ = cluster_bootstrap_curve(
        (sub_H["thr_0.7"] - h_sub_base_vec) - (ctrl_H["thr_0.7"] - h_ctrl_base_vec), cluster_dates, seed=BOOTSTRAP_SEED + 12
    )

    # Centered dH curves
    c_sub_m, c_sub_lo, c_sub_hi, _ = cluster_bootstrap_curve(sub_dH_cent["thr_0.7"], cluster_dates, seed=BOOTSTRAP_SEED + 6)
    c_ctrl_m, c_ctrl_lo, c_ctrl_hi, _ = cluster_bootstrap_curve(ctrl_dH_cent["thr_0.7"], cluster_dates, seed=BOOTSTRAP_SEED + 7)

    # Equinox (Mar+Sep) dH curves
    eq_mask = ev_df["is_equinox_mar_sep"].to_numpy(dtype=bool)
    eq_sub_m, eq_sub_lo, eq_sub_hi, eq_n = cluster_bootstrap_curve(p_sub[eq_mask], cluster_dates[eq_mask], seed=BOOTSTRAP_SEED + 8)
    eq_ctrl_m, eq_ctrl_lo, eq_ctrl_hi, _ = cluster_bootstrap_curve(p_ctrl[eq_mask], cluster_dates[eq_mask], seed=BOOTSTRAP_SEED + 9)

    curves_1min = pd.DataFrame({
        "lag_min": lags,
        "window_start_lag_min": lags - (WINDOW_LEN - 1),
        "window_end_lag_min": lags,
        "n_valid_pairs_events": diff_n,
        "dH_r07_sub_mean": np.round(sub_m, 6),
        "dH_r07_sub_ci95_lo": np.round(sub_lo, 6),
        "dH_r07_sub_ci95_hi": np.round(sub_hi, 6),
        "dH_r07_ctrl_mean": np.round(ctrl_m, 6),
        "dH_r07_ctrl_ci95_lo": np.round(ctrl_lo, 6),
        "dH_r07_ctrl_ci95_hi": np.round(ctrl_hi, 6),
        "dH_r07_diff_mean": np.round(diff_m, 6),
        "dH_r07_diff_ci95_lo": np.round(diff_lo, 6),
        "dH_r07_diff_ci95_hi": np.round(diff_hi, 6),
        "dH_mean_r_sub": np.round(np.nanmean(sub_dH["mean_r"], axis=0), 6),
        "dH_mean_r_ctrl": np.round(np.nanmean(ctrl_dH["mean_r"], axis=0), 6),
        "H_level_r07_sub_mean": np.round(h_sub_m, 6),
        "H_level_r07_sub_ci95_lo": np.round(h_sub_lo, 6),
        "H_level_r07_sub_ci95_hi": np.round(h_sub_hi, 6),
        "H_level_r07_ctrl_mean": np.round(h_ctrl_m, 6),
        "H_level_r07_ctrl_ci95_lo": np.round(h_ctrl_lo, 6),
        "H_level_r07_ctrl_ci95_hi": np.round(h_ctrl_hi, 6),
        "H_level_r07_diff_mean": np.round(h_diff_m, 6),
        "H_level_r07_diff_ci95_lo": np.round(h_diff_lo, 6),
        "H_level_r07_diff_ci95_hi": np.round(h_diff_hi, 6),
        "dH_r07_did_curve_mean": np.round(did_curve_dH_m, 6),
        "dH_r07_did_curve_ci95_lo": np.round(did_curve_dH_lo, 6),
        "dH_r07_did_curve_ci95_hi": np.round(did_curve_dH_hi, 6),
        "H_level_r07_did_curve_mean": np.round(did_curve_H_m, 6),
        "H_level_r07_did_curve_ci95_lo": np.round(did_curve_H_lo, 6),
        "H_level_r07_did_curve_ci95_hi": np.round(did_curve_H_hi, 6),
        "dH_centered_r07_sub_mean": np.round(c_sub_m, 6),
        "dH_centered_r07_sub_ci95_lo": np.round(c_sub_lo, 6),
        "dH_centered_r07_sub_ci95_hi": np.round(c_sub_hi, 6),
        "dH_centered_r07_ctrl_mean": np.round(c_ctrl_m, 6),
        "dH_r07_equinox_sub_mean": np.round(eq_sub_m, 6),
        "dH_r07_equinox_sub_ci95_lo": np.round(eq_sub_lo, 6),
        "dH_r07_equinox_sub_ci95_hi": np.round(eq_sub_hi, 6),
        "dH_r07_equinox_ctrl_mean": np.round(eq_ctrl_m, 6),
        "dH_r07_equinox_n": eq_n,
    })
    for thr in SENSITIVITY_THRESHOLDS:
        curves_1min[f"dH_r{int(round(thr*10)):02d}_sub_mean"] = np.round(np.nanmean(sub_dH[f"thr_{thr:.1f}"], axis=0), 6)
        curves_1min[f"dH_r{int(round(thr*10)):02d}_ctrl_mean"] = np.round(np.nanmean(ctrl_dH[f"thr_{thr:.1f}"], axis=0), 6)
    for gname in pair_group_masks:
        curves_1min[f"dH_band_{gname}_sub_mean"] = np.round(np.nanmean(sub_dH[f"band_{gname}"], axis=0), 6)
        curves_1min[f"dH_band_{gname}_ctrl_mean"] = np.round(np.nanmean(ctrl_dH[f"band_{gname}"], axis=0), 6)

    curves_1min.to_csv(res_dir / "superposed_curves_1min.csv", index=False)
    curves_1min[curves_1min["lag_min"] % 5 == 0].to_csv(res_dir / "superposed_curves_5min.csv", index=False)

    # Grouped DiD table across primary + all sensitivities + subgroups
    sml_abs = np.abs(ev_df["SML_change"].to_numpy(dtype=float))
    sml_med = float(np.nanmedian(sml_abs))
    strong_mask = np.isfinite(sml_abs) & (sml_abs >= sml_med)
    mod_mask = np.isfinite(sml_abs) & (sml_abs < sml_med)
    night_mask = (ev_df["MLT"].to_numpy(dtype=float) >= 20.0) | (ev_df["MLT"].to_numpy(dtype=float) <= 4.0)
    non_night_mask = np.isfinite(ev_df["MLT"].to_numpy(dtype=float)) & (~night_mask)

    # Also 5-minute resolution check (subsampled lags divisible by 5)
    lags_5m_mask = (lags % 5 == 0)
    lags_5m = lags[lags_5m_mask]

    # SOPHIE star-missing ('*') sensitivity masks (do not treat unmonitored SML as magnetic quiet)
    no_star_pm90_mask = ~ev_df["pair_hits_sophie_star_pm90m"].to_numpy(dtype=bool)
    no_jul6_7_mask = ~ev_df["pair_on_jul6_7"].to_numpy(dtype=bool)

    all_did_rows: List[Dict] = []
    scenarios = [
        ("PRIMARY_dH_causal_r>=0.7_full2022", p_sub, p_ctrl, None, 1000),
        ("SENS_dH_exclude_sophie_star_pm90m", p_sub, p_ctrl, no_star_pm90_mask, 1200),
        ("SENS_dH_exclude_jul6_7_days", p_sub, p_ctrl, no_jul6_7_mask, 1400),
        ("SENS_dH_causal_r>=0.5", sub_dH["thr_0.5"], ctrl_dH["thr_0.5"], None, 2000),
        ("SENS_dH_causal_r>=0.6", sub_dH["thr_0.6"], ctrl_dH["thr_0.6"], None, 3000),
        ("SENS_dH_causal_r>=0.8", sub_dH["thr_0.8"], ctrl_dH["thr_0.8"], None, 4000),
        ("SENS_dH_causal_abs_r>=0.7", sub_dH["abs_thr_0.7"], ctrl_dH["abs_thr_0.7"], None, 5000),
        ("SENS_dH_causal_mean_r", sub_dH["mean_r"], ctrl_dH["mean_r"], None, 6000),
        ("SENS_H_level_causal_r>=0.7", sub_H["thr_0.7"], ctrl_H["thr_0.7"], None, 7000),
        ("SENS_H_level_exclude_sophie_star_pm90m", sub_H["thr_0.7"], ctrl_H["thr_0.7"], no_star_pm90_mask, 7500),
        ("SENS_dH_fixed_common_stations_r>=0.7", sub_dH_fixed["thr_0.7"], ctrl_dH_fixed["thr_0.7"], None, 8000),
        ("DIAG_dH_centered_30m_noncausal_r>=0.7", sub_dH_cent["thr_0.7"], ctrl_dH_cent["thr_0.7"], None, 9000),
        ("SUBGROUP_equinox_Mar_Sep_2022", p_sub, p_ctrl, eq_mask, 10000),
        ("SUBGROUP_other_months_2022", p_sub, p_ctrl, ~eq_mask, 11000),
        (f"SUBGROUP_strong_SML_ge_{int(round(sml_med))}nT", p_sub, p_ctrl, strong_mask, 12000),
        (f"SUBGROUP_moderate_SML_lt_{int(round(sml_med))}nT", p_sub, p_ctrl, mod_mask, 13000),
        ("SUBGROUP_nightside_MLT_20_04", p_sub, p_ctrl, night_mask, 14000),
        ("SUBGROUP_other_MLT_04_20", p_sub, p_ctrl, non_night_mask, 15000),
    ]
    for sc_name, sc_sub, sc_ctrl, sc_mask, seed_off in scenarios:
        all_did_rows.extend(summarize_did_scenario(sc_name, sc_sub, sc_ctrl, lags, cluster_dates, sc_mask, seed_off))

    # 5-min resolution sensitivity
    all_did_rows.extend(
        summarize_did_scenario(
            "SENS_dH_causal_5min_resolution_r>=0.7",
            p_sub[:, lags_5m_mask],
            p_ctrl[:, lags_5m_mask],
            lags_5m,
            cluster_dates,
            None,
            16000,
        )
    )

    # Latitude-band pair decompositions
    for idx_g, gname in enumerate(pair_group_masks):
        all_did_rows.extend(
            summarize_did_scenario(
                f"BAND_{gname}_r>=0.7",
                sub_dH[f"band_{gname}"],
                ctrl_dH[f"band_{gname}"],
                lags,
                cluster_dates,
                None,
                17000 + 1000 * idx_g,
            )
        )

    did_df = pd.DataFrame(all_did_rows)
    did_df.to_csv(res_dir / "grouped_did_summary.csv", index=False)

    # Paired H vs dH DiD comparison on the exact same N=488 event sample (exploratory diagnostic)
    paired_h_dh_rows = []
    for idx_w, (clbl, col_dh, col_h, col_diff) in enumerate([
        ("pre_-15_-5_vs_base_-55_-35", "DiD_pre", "DiD_pre_levelH", "DiD_H_minus_dH_pre"),
        ("post_+5_+15_vs_base_-55_-35", "DiD_post", "DiD_post_levelH", "DiD_H_minus_dH_post"),
        ("late_post_+20_+35_vs_base_-55_-35", "DiD_latepost", "DiD_latepost_levelH", "DiD_H_minus_dH_latepost"),
        ("strict_post_+31_+45_vs_base_-55_-35", "DiD_strictpost", "DiD_strictpost_levelH", "DiD_H_minus_dH_strictpost"),
    ], start=1):
        # Reuse exact same cluster-bootstrap seeds as grouped_did_summary.csv for dH (+1000) and H (+7000)
        st_dh = cluster_bootstrap_mean(per_event[col_dh].to_numpy(), cluster_dates, seed=BOOTSTRAP_SEED + 1000 + idx_w)
        st_h = cluster_bootstrap_mean(per_event[col_h].to_numpy(), cluster_dates, seed=BOOTSTRAP_SEED + 7000 + idx_w)
        st_df = cluster_bootstrap_mean(per_event[col_diff].to_numpy(), cluster_dates, seed=BOOTSTRAP_SEED + 25000 + idx_w)
        paired_h_dh_rows.append({
            "contrast": clbl,
            "n_events": st_df["n_events"],
            "n_event_dates": st_df["n_clusters"],
            "dH_did_mean": st_dh["mean"],
            "dH_did_ci95_lo": st_dh["ci95_lo"],
            "dH_did_ci95_hi": st_dh["ci95_hi"],
            "H_level_did_mean": st_h["mean"],
            "H_level_did_ci95_lo": st_h["ci95_lo"],
            "H_level_did_ci95_hi": st_h["ci95_hi"],
            "paired_H_minus_dH_did_mean": st_df["mean"],
            "paired_H_minus_dH_did_median": st_df["median"],
            "paired_H_minus_dH_boot_se": st_df["boot_se"],
            "paired_H_minus_dH_ci95_lo": st_df["ci95_lo"],
            "paired_H_minus_dH_ci95_hi": st_df["ci95_hi"],
            "paired_H_minus_dH_p_two_sided": st_df["p_two_sided"],
            "note": "Exploratory diagnostic comparing level H vs first-difference dH on identical matched events",
        })
    pd.DataFrame(paired_h_dh_rows).to_csv(res_dir / "paired_H_vs_dH_comparison.csv", index=False)

    # Save exact bootstrap replicates for primary DiD so Fig 2 can plot true empirical distributions
    def get_boot_dist(vals: np.ndarray, cl_ids: np.ndarray, seed: int) -> np.ndarray:
        ok = np.isfinite(vals)
        v, cl = vals[ok], cl_ids[ok]
        uniq, inv = np.unique(cl, return_inverse=True)
        n_cl = len(uniq)
        cs = np.bincount(inv, weights=v, minlength=n_cl)
        cc = np.bincount(inv, minlength=n_cl).astype(np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_cl, size=(BOOTSTRAP_REPS, n_cl))
        return cs[idx].sum(axis=1) / cc[idx].sum(axis=1)

    boot_pre = get_boot_dist(per_event["DiD_pre"].to_numpy(), cluster_dates, BOOTSTRAP_SEED + 1001)
    boot_post = get_boot_dist(per_event["DiD_post"].to_numpy(), cluster_dates, BOOTSTRAP_SEED + 1002)
    boot_latepost = get_boot_dist(per_event["DiD_latepost"].to_numpy(), cluster_dates, BOOTSTRAP_SEED + 1003)
    boot_strictpost = get_boot_dist(per_event["DiD_strictpost"].to_numpy(), cluster_dates, BOOTSTRAP_SEED + 1004)
    np.savez_compressed(
        res_dir / "primary_bootstrap_dists.npz",
        boot_pre=boot_pre,
        boot_post=boot_post,
        boot_latepost=boot_latepost,
        boot_strictpost=boot_strictpost,
    )

    # Document exact causal trailing 30-min window overlap geometry
    overlap_audit = {
        "trailing_window_length_min": WINDOW_LEN,
        "signal_definition": "dH(t) = H(t) - H(t-1 min), where H(t) = sqrt(X(t)^2 + Y(t)^2)",
        "windows": {
            "baseline": {
                "evaluation_lags": list(BASELINE_WINDOW),
                "dH_samples_span": [BASELINE_WINDOW[0] - (WINDOW_LEN - 1), BASELINE_WINDOW[1]],
                "H_samples_span": [BASELINE_WINDOW[0] - WINDOW_LEN, BASELINE_WINDOW[1]],
                "post_onset_fraction_range": [0.0, 0.0],
            },
            "pre_onset": {
                "evaluation_lags": list(PRE_WINDOW),
                "dH_samples_span": [PRE_WINDOW[0] - (WINDOW_LEN - 1), PRE_WINDOW[1]],
                "H_samples_span": [PRE_WINDOW[0] - WINDOW_LEN, PRE_WINDOW[1]],
                "post_onset_fraction_range": [0.0, 0.0],
                "overlap_with_baseline_dH_samples": "[-44, -35] (10 min overlap at lag=-15, decreasing to 0 min overlap for lags >= -5)",
            },
            "post_onset": {
                "evaluation_lags": list(POST_WINDOW),
                "dH_samples_span": [POST_WINDOW[0] - (WINDOW_LEN - 1), POST_WINDOW[1]],
                "H_samples_span": [POST_WINDOW[0] - WINDOW_LEN, POST_WINDOW[1]],
                "post_onset_fraction_range": [round(6 / 30, 4), round(16 / 30, 4)],
                "overlap_with_pre_onset_dH_samples": "[-24, -5] (up to 20 min shared with pre-onset trailing window)",
            },
            "late_post_supplementary": {
                "evaluation_lags": list(LATE_POST_WINDOW),
                "dH_samples_span": [LATE_POST_WINDOW[0] - (WINDOW_LEN - 1), LATE_POST_WINDOW[1]],
                "H_samples_span": [LATE_POST_WINDOW[0] - WINDOW_LEN, LATE_POST_WINDOW[1]],
                "post_onset_fraction_range": [round(21 / 30, 4), 1.0],
                "note": "Still touches pre-onset minutes down to -9 min (dH) / -10 min (H) at lag=+20; not strictly post-onset.",
            },
            "strict_post_supplementary": {
                "evaluation_lags": list(STRICT_POST_WINDOW),
                "dH_samples_span": [STRICT_POST_WINDOW[0] - (WINDOW_LEN - 1), STRICT_POST_WINDOW[1]],
                "H_samples_span": [STRICT_POST_WINDOW[0] - WINDOW_LEN, STRICT_POST_WINDOW[1]],
                "post_onset_fraction_range": [1.0, 1.0],
                "note": "100% strictly post-onset for both dH ([+2,+45]) and H ([+1,+45]); zero overlap with pre-onset or onset minute 0.",
            },
        },
        "sml_median_abs_change_nT": round(sml_med, 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (res_dir / "window_overlap_audit.json").write_text(json.dumps(overlap_audit, indent=2), encoding="utf-8")

    # Print headline summary table
    print("\n=== PRIMARY & KEY SENSITIVITY DiD RESULTS ===")
    key = did_df[did_df["scenario"].isin([
        "PRIMARY_dH_causal_r>=0.7_full2022",
        "SENS_dH_exclude_sophie_star_pm90m",
        "SENS_dH_exclude_jul6_7_days",
        "SENS_H_level_causal_r>=0.7",
        "SENS_H_level_exclude_sophie_star_pm90m",
    ])]
    for _, r in key.iterrows():
        print(
            f"  {r['scenario']:38s} | {r['contrast']:35s} | N={int(r['n_events']):3d} (d={int(r['n_event_dates']):3d}) | "
            f"DiD={r['did_mean']:+.5f} [{r['did_ci95_lo']:+.5f}, {r['did_ci95_hi']:+.5f}] p={r['did_p_two_sided']:.4f}"
        )
    print("\n=== PAIRED (H - dH) DiD COMPARISON (SAME N=488 EVENTS) ===")
    for r in paired_h_dh_rows:
        print(
            f"  {r['contrast']:35s} | H={r['H_level_did_mean']:+.5f} | dH={r['dH_did_mean']:+.5f} | "
            f"H-dH={r['paired_H_minus_dH_did_mean']:+.5f} [{r['paired_H_minus_dH_ci95_lo']:+.5f}, {r['paired_H_minus_dH_ci95_hi']:+.5f}] p={r['paired_H_minus_dH_p_two_sided']:.4f}"
        )


if __name__ == "__main__":
    main()
