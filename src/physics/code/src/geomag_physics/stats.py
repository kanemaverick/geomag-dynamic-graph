"""Event-level superposed epoch statistics, bootstrap/sign-permutation CIs, and confounder controls."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


def event_bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261223,
) -> tuple[float, float, float, float]:
    """Event-level bootstrap mean, median, and (1 - alpha) percentile CI on finite values."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean_val = float(np.mean(x))
    med_val = float(np.median(x))
    if n == 1:
        return mean_val, med_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = x[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, med_val, lo, hi


def event_sign_permutation_pvalue(
    values: np.ndarray,
    n_perm: int = 10000,
    seed: int = 20261223,
    exact_max_n: int = 14,
) -> tuple[float, str]:
    """Two-sided event-level sign-flip permutation p-value for H0: symmetric around 0.

    Uses exact 2^N enumeration when N <= exact_max_n, otherwise Monte Carlo with +1 correction.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return np.nan, "empty"

    obs = abs(float(np.mean(x)))
    if np.all(x == 0.0):
        return 1.0, "degenerate"

    if n <= exact_max_n:
        # Exact enumeration over all 2^n sign assignments
        n_states = 1 << n
        bits = ((np.arange(n_states, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1)
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = np.abs((signs @ x) / n)
        pval = float(np.mean(perm_means >= obs - 1e-15))
        return pval, f"exact_2^{n}"

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    perm_means = np.abs((signs @ x) / n)
    pval = float((np.sum(perm_means >= obs - 1e-15) + 1.0) / (n_perm + 1.0))
    return pval, f"mc_{n_perm}"


def _build_t_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Index an hourly table by integer t_idx for O(1) vectorized lag extraction."""
    if "t_idx" not in df.columns:
        raise ValueError("Hourly DataFrame must contain 't_idx'")
    return df.set_index("t_idx", drop=False)


def extract_epoch_matrix(
    hourly_indexed: pd.DataFrame,
    center_t_indices: np.ndarray,
    metric: str,
    lags: Sequence[int],
) -> np.ndarray:
    """Extract (E, L) matrix of metric values for events centered at center_t_indices."""
    centers = np.asarray(center_t_indices, dtype=np.int64)
    lags_arr = np.asarray(list(lags), dtype=np.int64)
    n_e = centers.size
    n_l = lags_arr.size
    mat = np.full((n_e, n_l), np.nan, dtype=np.float64)
    if n_e == 0 or metric not in hourly_indexed.columns:
        return mat

    col = hourly_indexed[metric]
    t_grid = centers[:, None] + lags_arr[None, :]
    flat = t_grid.ravel()
    vals = col.reindex(flat).to_numpy(dtype=np.float64)
    return vals.reshape(n_e, n_l)


def compute_superposed_epoch_table(
    hourly_df: pd.DataFrame,
    events_df: pd.DataFrame,
    controls_df: pd.DataFrame,
    metrics: Sequence[str],
    lags: Sequence[int] = tuple(range(-24, 25)),
    n_boot: int = 5000,
    seed: int = 20261223,
) -> pd.DataFrame:
    """Compute superposed epoch means, medians, and event-level 95% bootstrap CIs for lags -24..+24."""
    merged = events_df.merge(
        controls_df[["event_id", "control_t_idx", "matched"]],
        on="event_id",
        how="left",
    )
    matched = merged[merged["matched"] == True].copy()  # noqa: E712
    storm_ts = matched["t_idx"].to_numpy(dtype=np.int64)
    ctrl_ts = matched["control_t_idx"].to_numpy(dtype=np.int64)

    indexed = _build_t_lookup(hourly_df)
    lags_list = list(lags)
    rows: list[dict[str, object]] = []

    for m_i, metric in enumerate(metrics):
        s_mat = extract_epoch_matrix(indexed, storm_ts, metric, lags_list)
        c_mat = extract_epoch_matrix(indexed, ctrl_ts, metric, lags_list)
        d_mat = s_mat - c_mat

        for l_i, lag in enumerate(lags_list):
            s_col = s_mat[:, l_i]
            c_col = c_mat[:, l_i]
            d_col = d_mat[:, l_i]

            s_mean, s_med, s_lo, s_hi = event_bootstrap_ci(
                s_col, n_boot=n_boot, seed=seed + m_i * 1000 + l_i
            )
            c_mean, c_med, c_lo, c_hi = event_bootstrap_ci(
                c_col, n_boot=n_boot, seed=seed + 500000 + m_i * 1000 + l_i
            )
            d_mean, d_med, d_lo, d_hi = event_bootstrap_ci(
                d_col, n_boot=n_boot, seed=seed + 900000 + m_i * 1000 + l_i
            )
            rows.append(
                {
                    "metric": metric,
                    "lag_h": int(lag),
                    "n_events_total": int(storm_ts.size),
                    "n_storm_valid": int(np.isfinite(s_col).sum()),
                    "n_ctrl_valid": int(np.isfinite(c_col).sum()),
                    "n_paired_valid": int(np.isfinite(d_col).sum()),
                    "storm_mean": s_mean,
                    "storm_median": s_med,
                    "storm_ci95_lo": s_lo,
                    "storm_ci95_hi": s_hi,
                    "ctrl_mean": c_mean,
                    "ctrl_median": c_med,
                    "ctrl_ci95_lo": c_lo,
                    "ctrl_ci95_hi": c_hi,
                    "diff_mean": d_mean,
                    "diff_median": d_med,
                    "diff_ci95_lo": d_lo,
                    "diff_ci95_hi": d_hi,
                }
            )

    return pd.DataFrame(rows)


def compute_pre_vs_far_summary(
    hourly_df: pd.DataFrame,
    events_df: pd.DataFrame,
    controls_df: pd.DataFrame,
    metrics: Sequence[str],
    pre_lags: Sequence[int] = (-3, -2, -1),
    far_lags: Sequence[int] = tuple(range(-24, -14)),
    n_boot: int = 10000,
    n_perm: int = 10000,
    seed: int = 20261223,
    label: str = "primary",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare pre-crossing window (-3..-1h) vs disjoint far-pre baseline (-24..-15h).

    Returns
    -------
    summary_df : metric-level event-bootstrap CIs and sign-permutation p-values
    event_detail_df : per-event pre, far, delta, control, and DiD values (for auditing & regression)
    """
    merged = events_df.merge(
        controls_df[["event_id", "control_t_idx", "matched"]],
        on="event_id",
        how="left",
    )
    matched = merged[merged["matched"] == True].copy()  # noqa: E712
    storm_ts = matched["t_idx"].to_numpy(dtype=np.int64)
    ctrl_ts = matched["control_t_idx"].to_numpy(dtype=np.int64)
    event_ids = matched["event_id"].to_numpy(dtype=np.int64)

    indexed = _build_t_lookup(hourly_df)
    summary_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []

    def _row_nanmean(mat: np.ndarray) -> np.ndarray:
        out = np.full(mat.shape[0], np.nan, dtype=np.float64)
        for i in range(mat.shape[0]):
            v = mat[i]
            if np.any(np.isfinite(v)):
                out[i] = float(np.nanmean(v))
        return out

    for m_i, metric in enumerate(metrics):
        s_pre = _row_nanmean(extract_epoch_matrix(indexed, storm_ts, metric, pre_lags))
        s_far = _row_nanmean(extract_epoch_matrix(indexed, storm_ts, metric, far_lags))
        c_pre = _row_nanmean(extract_epoch_matrix(indexed, ctrl_ts, metric, pre_lags))
        c_far = _row_nanmean(extract_epoch_matrix(indexed, ctrl_ts, metric, far_lags))

        s_delta = s_pre - s_far
        c_delta = c_pre - c_far
        did = s_delta - c_delta
        pre_diff = s_pre - c_pre

        for e_i in range(event_ids.size):
            detail_rows.append(
                {
                    "analysis_label": label,
                    "event_id": int(event_ids[e_i]),
                    "metric": metric,
                    "storm_pre": float(s_pre[e_i]),
                    "storm_far": float(s_far[e_i]),
                    "storm_delta": float(s_delta[e_i]),
                    "ctrl_pre": float(c_pre[e_i]),
                    "ctrl_far": float(c_far[e_i]),
                    "ctrl_delta": float(c_delta[e_i]),
                    "did_storm_minus_ctrl": float(did[e_i]),
                    "pre_level_storm_minus_ctrl": float(pre_diff[e_i]),
                }
            )

        sd_mean, sd_med, sd_lo, sd_hi = event_bootstrap_ci(
            s_delta, n_boot=n_boot, seed=seed + m_i * 10 + 1
        )
        cd_mean, cd_med, cd_lo, cd_hi = event_bootstrap_ci(
            c_delta, n_boot=n_boot, seed=seed + m_i * 10 + 2
        )
        did_mean, did_med, did_lo, did_hi = event_bootstrap_ci(
            did, n_boot=n_boot, seed=seed + m_i * 10 + 3
        )
        pd_mean, pd_med, pd_lo, pd_hi = event_bootstrap_ci(
            pre_diff, n_boot=n_boot, seed=seed + m_i * 10 + 4
        )

        p_storm, perm_mode_s = event_sign_permutation_pvalue(
            s_delta, n_perm=n_perm, seed=seed + m_i * 10 + 5
        )
        p_did, perm_mode_d = event_sign_permutation_pvalue(
            did, n_perm=n_perm, seed=seed + m_i * 10 + 6
        )
        p_pre, _ = event_sign_permutation_pvalue(
            pre_diff, n_perm=n_perm, seed=seed + m_i * 10 + 7
        )

        summary_rows.append(
            {
                "analysis_label": label,
                "metric": metric,
                "n_pairs_total": int(event_ids.size),
                "n_valid_storm_delta": int(np.isfinite(s_delta).sum()),
                "n_valid_did": int(np.isfinite(did).sum()),
                "storm_far_mean": float(np.nanmean(s_far)) if np.any(np.isfinite(s_far)) else np.nan,
                "storm_pre_mean": float(np.nanmean(s_pre)) if np.any(np.isfinite(s_pre)) else np.nan,
                "ctrl_far_mean": float(np.nanmean(c_far)) if np.any(np.isfinite(c_far)) else np.nan,
                "ctrl_pre_mean": float(np.nanmean(c_pre)) if np.any(np.isfinite(c_pre)) else np.nan,
                "storm_delta_mean": sd_mean,
                "storm_delta_median": sd_med,
                "storm_delta_ci95_lo": sd_lo,
                "storm_delta_ci95_hi": sd_hi,
                "storm_delta_perm_p": p_storm,
                "ctrl_delta_mean": cd_mean,
                "ctrl_delta_ci95_lo": cd_lo,
                "ctrl_delta_ci95_hi": cd_hi,
                "did_mean": did_mean,
                "did_median": did_med,
                "did_ci95_lo": did_lo,
                "did_ci95_hi": did_hi,
                "did_perm_p": p_did,
                "pre_diff_mean": pd_mean,
                "pre_diff_median": pd_med,
                "pre_diff_ci95_lo": pd_lo,
                "pre_diff_ci95_hi": pd_hi,
                "pre_diff_perm_p": p_pre,
                "perm_method": perm_mode_d if np.isfinite(p_did) else perm_mode_s,
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def _ols_cluster_robust(
    y: np.ndarray,
    X: np.ndarray,
    cluster_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """OLS with Liang-Zeger / CR1 cluster-robust standard errors (clustered by matched event pair).

    Returns (beta, se, t_stat, p_val, r2).
    """
    n, k = X.shape
    if n <= k + 1:
        nan_v = np.full(k, np.nan)
        return nan_v, nan_v, nan_v, nan_v, np.nan

    # Drop any collinear columns gracefully via lstsq + pinv
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    tss = float(np.sum((y - np.mean(y)) ** 2))
    rss = float(np.sum(resid ** 2))
    r2 = 1.0 - (rss / tss) if tss > 1e-15 else np.nan

    XtX_inv = np.linalg.pinv(X.T @ X)
    uniq_c = np.unique(cluster_ids)
    g = uniq_c.size
    meat = np.zeros((k, k), dtype=np.float64)
    for c in uniq_c:
        m = cluster_ids == c
        score_c = X[m].T @ resid[m]
        meat += np.outer(score_c, score_c)

    # Small-sample CR1 adjustment: (G/(G-1)) * ((N-1)/(N-K))
    dof = max(g - 1, 1)
    scale = (g / dof) * ((n - 1.0) / max(n - k, 1.0)) if g > 1 else 1.0
    cov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se > 0, beta / se, np.nan)
    p_val = np.where(np.isfinite(t_stat), 2.0 * sp_stats.t.sf(np.abs(t_stat), df=dof), np.nan)
    return beta, se, t_stat, p_val, r2


def run_confounder_control_regressions(
    hourly_df: pd.DataFrame,
    events_df: pd.DataFrame,
    controls_df: pd.DataFrame,
    target_metrics: Sequence[str],
    pre_lags: Sequence[int] = (-3, -2, -1),
    far_lags: Sequence[int] = tuple(range(-24, -14)),
    label: str = "dst50_nonoverlap",
) -> pd.DataFrame:
    """Quantify storm-vs-control pre-crossing network difference before & after controlling confounders.

    Builds a matched pair-level dataset (2 rows per pair: storm pre-3..1h & control pre-3..1h)
    for BOTH pre-crossing level `M_pre` and baseline-subtracted shift `delta_M = M_pre - M_far`:
      - M0_unadjusted: ~ 1 + is_storm
      - M1_dst_and_trend: + dst_pre + ddst_3h_pre + ddst_6h_pre + dst_12h_min_pre
      - M2_plus_solar_wind: + bs_12h_pre + speed_12h_pre + pressure_12h_pre + ey_12h_pre
      - M3_plus_amplitude_cm: + dh_rms_median_pre + cm_evr_pre
    Standard errors are clustered by matched event pair (event_id).
    """
    merged = events_df.merge(
        controls_df[["event_id", "control_t_idx", "matched"]],
        on="event_id",
        how="left",
    )
    matched = merged[merged["matched"] == True].copy()  # noqa: E712
    if matched.empty:
        return pd.DataFrame()

    indexed = _build_t_lookup(hourly_df)

    # Covariate column mapping (available on hourly_df)
    cov_specs = {
        "M0_unadjusted": [],
        "M1_dst_and_trend": ["dst", "ddst_3h", "ddst_6h", "dst_12h_min"],
        "M2_plus_solar_wind": [
            "dst",
            "ddst_3h",
            "ddst_6h",
            "dst_12h_min",
            "bs_12h_mean",
            "speed_12h_mean",
            "pressure_12h_mean",
            "ey_12h_mean",
        ],
        "M3_plus_amplitude_cm": [
            "dst",
            "ddst_3h",
            "ddst_6h",
            "dst_12h_min",
            "bs_12h_mean",
            "speed_12h_mean",
            "pressure_12h_mean",
            "ey_12h_mean",
            "dh_rms_median",
            "cm_evr",
        ],
    }

    def _agg_pre(t_arr: np.ndarray, col: str) -> np.ndarray:
        mat = extract_epoch_matrix(indexed, t_arr, col, pre_lags)
        out = np.full(mat.shape[0], np.nan, dtype=np.float64)
        for i in range(mat.shape[0]):
            if np.any(np.isfinite(mat[i])):
                out[i] = float(np.nanmean(mat[i]))
        return out

    def _agg_far(t_arr: np.ndarray, col: str) -> np.ndarray:
        mat = extract_epoch_matrix(indexed, t_arr, col, far_lags)
        out = np.full(mat.shape[0], np.nan, dtype=np.float64)
        for i in range(mat.shape[0]):
            if np.any(np.isfinite(mat[i])):
                out[i] = float(np.nanmean(mat[i]))
        return out

    storm_ts = matched["t_idx"].to_numpy(dtype=np.int64)
    ctrl_ts = matched["control_t_idx"].to_numpy(dtype=np.int64)
    ev_ids = matched["event_id"].to_numpy(dtype=np.int64)

    all_covs = sorted({c for cols in cov_specs.values() for c in cols if c in indexed.columns})
    cov_data_s = {c: _agg_pre(storm_ts, c) for c in all_covs}
    cov_data_c = {c: _agg_pre(ctrl_ts, c) for c in all_covs}

    rows: list[dict[str, object]] = []
    for metric in target_metrics:
        if metric not in indexed.columns:
            continue
        s_pre = _agg_pre(storm_ts, metric)
        c_pre = _agg_pre(ctrl_ts, metric)
        s_far = _agg_far(storm_ts, metric)
        c_far = _agg_far(ctrl_ts, metric)

        for outcome_type, y_s, y_c in (
            ("pre_level", s_pre, c_pre),
            ("delta_pre_minus_far", s_pre - s_far, c_pre - c_far),
        ):
            y_all = np.concatenate([y_s, y_c])
            is_storm = np.concatenate([np.ones_like(y_s), np.zeros_like(y_c)])
            clusters = np.concatenate([ev_ids, ev_ids])

            beta_m0 = np.nan
            for model_name, req_covs in cov_specs.items():
                avail_covs = [c for c in req_covs if c in all_covs]
                cols_list = [np.ones_like(y_all), is_storm]
                for c in avail_covs:
                    cols_list.append(np.concatenate([cov_data_s[c], cov_data_c[c]]))
                X_full = np.column_stack(cols_list)

                valid = np.isfinite(y_all) & np.all(np.isfinite(X_full), axis=1)
                n_obs = int(valid.sum())
                n_clusters = int(np.unique(clusters[valid]).size) if n_obs > 0 else 0
                if n_obs <= X_full.shape[1] + 2 or n_clusters < 3:
                    rows.append(
                        {
                            "analysis_label": label,
                            "metric": metric,
                            "outcome_type": outcome_type,
                            "model": model_name,
                            "covariates_used": ",".join(avail_covs),
                            "n_obs": n_obs,
                            "n_pairs": n_clusters,
                            "beta_storm": np.nan,
                            "se_cluster": np.nan,
                            "t_stat": np.nan,
                            "p_value": np.nan,
                            "r2": np.nan,
                            "attenuation_vs_m0_pct": np.nan,
                        }
                    )
                    continue

                # Standardize covariates (columns >= 2) for numerical conditioning
                X_use = X_full[valid].copy()
                for j in range(2, X_use.shape[1]):
                    sd = float(np.std(X_use[:, j]))
                    if sd > 1e-12:
                        X_use[:, j] = (X_use[:, j] - float(np.mean(X_use[:, j]))) / sd

                beta, se, t_stat, p_val, r2 = _ols_cluster_robust(
                    y_all[valid], X_use, clusters[valid]
                )
                b_s = float(beta[1])
                if model_name == "M0_unadjusted":
                    beta_m0 = b_s
                    atten = 0.0
                elif np.isfinite(beta_m0) and abs(beta_m0) > 1e-12:
                    atten = (1.0 - b_s / beta_m0) * 100.0
                else:
                    atten = np.nan

                rows.append(
                    {
                        "analysis_label": label,
                        "metric": metric,
                        "outcome_type": outcome_type,
                        "model": model_name,
                        "covariates_used": ",".join(avail_covs),
                        "n_obs": n_obs,
                        "n_pairs": n_clusters,
                        "beta_storm": b_s,
                        "se_cluster": float(se[1]),
                        "t_stat": float(t_stat[1]),
                        "p_value": float(p_val[1]),
                        "r2": float(r2),
                        "attenuation_vs_m0_pct": float(atten),
                    }
                )

    return pd.DataFrame(rows)


def compute_storm_subgroup_by_pre_dst(
    hourly_df: pd.DataFrame,
    events_df: pd.DataFrame,
    controls_df: pd.DataFrame,
    metrics: Sequence[str],
    dst_split_nt: float = -20.0,
    pre_lags: Sequence[int] = (-3, -2, -1),
    far_lags: Sequence[int] = tuple(range(-24, -14)),
    n_boot: int = 5000,
    seed: int = 20261223,
) -> pd.DataFrame:
    """Stratify storm events by whether Dst in [-3..-1]h is already depressed (<= -20 nT) vs quiet (> -20 nT)."""
    quiet_pre = events_df[events_df["dst_mean_pre3_1"] > dst_split_nt]
    depressed_pre = events_df[events_df["dst_mean_pre3_1"] <= dst_split_nt]
    parts = []
    for sub_label, sub_df in (
        (f"pre_dst_gt_{int(dst_split_nt)}nT", quiet_pre),
        (f"pre_dst_le_{int(dst_split_nt)}nT", depressed_pre),
    ):
        if sub_df.empty:
            continue
        sub_ctrl = controls_df[controls_df["event_id"].isin(sub_df["event_id"])]
        s_df, _ = compute_pre_vs_far_summary(
            hourly_df,
            sub_df,
            sub_ctrl,
            metrics,
            pre_lags=pre_lags,
            far_lags=far_lags,
            n_boot=n_boot,
            n_perm=n_boot,
            seed=seed,
            label=sub_label,
        )
        parts.append(s_df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fit_train_conditional_residuals(
    hourly_df: pd.DataFrame,
    target_metrics: Sequence[str],
    train_end_exclusive: str = "2022-01-01T00:00:00Z",
    ridge_alpha: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit conditional expectation models strictly on training hours (< 2022-01-01 UTC)
    and compute out-of-sample residuals M(t) - E[M(t) | Dst, dDst, SW, UT, DOY] on all hours.

    This separates already-started geomagnetic response (predictable from contemporaneous Dst,
    Dst 2h/6h trends, 12h Dst min, solar-wind drivers, and diurnal/seasonal cycle) from any
    genuine incremental network precursor in the independent 2023-2024 test period.

    Returns
    -------
    resid_df : DataFrame with t_idx and `<metric>_cond_resid` (and `<metric>_cond_pred`)
    fit_summary_df : Training/test R^2 and sample sizes per metric
    """
    ts = pd.to_datetime(hourly_df["time_start_utc"], utc=True)
    train_cutoff = pd.Timestamp(train_end_exclusive)
    is_train = (ts < train_cutoff).to_numpy()
    is_test = (ts >= pd.Timestamp("2023-01-01T00:00:00Z")).to_numpy()

    ut_rad = 2.0 * np.pi * (ts.dt.hour.to_numpy(dtype=np.float64) / 24.0)
    doy_rad = 2.0 * np.pi * (ts.dt.dayofyear.to_numpy(dtype=np.float64) / 365.25)

    # Construct nonlinear basis of contemporaneous Dst, Dst trends, and solar wind drivers
    dst = hourly_df["dst"].to_numpy(dtype=np.float64)
    ddst_2h = (
        hourly_df["ddst_2h"].to_numpy(dtype=np.float64)
        if "ddst_2h" in hourly_df.columns
        else hourly_df["ddst_3h"].to_numpy(dtype=np.float64)
    )
    ddst_6h = hourly_df["ddst_6h"].to_numpy(dtype=np.float64)
    dst_12m = hourly_df["dst_12h_min"].to_numpy(dtype=np.float64)
    bs_12 = hourly_df["bs_12h_mean"].to_numpy(dtype=np.float64)
    spd_12 = hourly_df["speed_12h_mean"].to_numpy(dtype=np.float64)
    prs_12 = hourly_df["pressure_12h_mean"].to_numpy(dtype=np.float64)
    ey_12 = hourly_df["ey_12h_mean"].to_numpy(dtype=np.float64)

    # Bounded piecewise-linear hinges + log-scaled Ey + active station count
    # (avoids quadratic blow-up during extreme out-of-sample superstorms like May 2024 Dst=-406 nT)
    dst_neg = np.minimum(dst, 0.0)
    dst_h30 = np.minimum(dst + 30.0, 0.0)
    dst_h60 = np.minimum(dst + 60.0, 0.0)
    ddst_neg = np.minimum(ddst_2h, 0.0)
    ey_log = np.log1p(np.maximum(ey_12, 0.0))
    n_act = (
        hourly_df["raw_t70_n_active"].to_numpy(dtype=np.float64)
        if "raw_t70_n_active" in hourly_df.columns
        else np.zeros(len(hourly_df), dtype=np.float64)
    )

    raw_features = np.column_stack(
        [
            dst,
            dst_neg,
            dst_h30,
            dst_h60,
            ddst_2h,
            ddst_neg,
            ddst_6h,
            dst_12m,
            bs_12,
            spd_12,
            prs_12,
            ey_12,
            ey_log,
            n_act,
            np.sin(ut_rad),
            np.cos(ut_rad),
            np.sin(doy_rad),
            np.cos(doy_rad),
        ]
    )
    feat_finite = np.all(np.isfinite(raw_features), axis=1)

    resid_cols: dict[str, np.ndarray] = {"t_idx": hourly_df["t_idx"].to_numpy(dtype=np.int64)}
    fit_rows: list[dict[str, object]] = []

    for metric in target_metrics:
        if metric not in hourly_df.columns:
            continue
        y = hourly_df[metric].to_numpy(dtype=np.float64)
        tr_ok = is_train & feat_finite & np.isfinite(y)
        n_tr = int(tr_ok.sum())
        pred = np.full(len(hourly_df), np.nan, dtype=np.float64)
        resid = np.full(len(hourly_df), np.nan, dtype=np.float64)

        if n_tr < 50:
            resid_cols[f"{metric}_cond_resid"] = resid
            fit_rows.append(
                {
                    "metric": metric,
                    "n_train": n_tr,
                    "n_test_eval": 0,
                    "train_r2": np.nan,
                    "test_r2": np.nan,
                    "ridge_alpha": ridge_alpha,
                }
            )
            continue

        # Standardize features strictly using TRAINING statistics (zero leakage)
        mu = np.mean(raw_features[tr_ok], axis=0)
        sd = np.std(raw_features[tr_ok], axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)

        Z_tr = (raw_features[tr_ok] - mu) / sd
        X_tr = np.column_stack([np.ones(n_tr, dtype=np.float64), Z_tr])
        y_tr = y[tr_ok]

        # Closed-form Ridge regression (do not penalize intercept)
        p = X_tr.shape[1]
        reg = np.eye(p, dtype=np.float64) * ridge_alpha
        reg[0, 0] = 0.0
        coef = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)

        # Evaluate on all rows with finite features
        eval_ok = feat_finite
        Z_ev = (raw_features[eval_ok] - mu) / sd
        X_ev = np.column_stack([np.ones(int(eval_ok.sum()), dtype=np.float64), Z_ev])
        pred[eval_ok] = X_ev @ coef
        resid = y - pred

        def _r2(mask: np.ndarray) -> float:
            m = mask & np.isfinite(y) & np.isfinite(pred)
            if int(m.sum()) < 10:
                return np.nan
            yv = y[m]
            pv = pred[m]
            tss = float(np.sum((yv - np.mean(yv)) ** 2))
            return 1.0 - float(np.sum((yv - pv) ** 2)) / tss if tss > 1e-15 else np.nan

        resid_cols[f"{metric}_cond_resid"] = resid
        fit_rows.append(
            {
                "metric": metric,
                "n_train": n_tr,
                "n_test_eval": int((is_test & np.isfinite(resid)).sum()),
                "train_r2": _r2(is_train),
                "test_r2": _r2(is_test),
                "ridge_alpha": ridge_alpha,
            }
        )

    return pd.DataFrame(resid_cols), pd.DataFrame(fit_rows)
