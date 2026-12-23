"""End-to-end reproducible CLI pipeline for geomagnetic network physical verification."""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time as pytime
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy

from . import __version__
from .events import (
    compute_at_risk_matching_balance,
    detect_dst_first_crossings,
    match_at_risk_controls,
    match_at_risk_controls_strict,
    match_quiet_controls,
)
from .io_data import (
    apply_common_mode_removal,
    compute_horizontal_H,
    compute_hourly_diff,
    compute_solar_wind_derived,
    load_hourly_npz,
)
from .network import (
    DEFAULT_MIN_COMMON,
    DEFAULT_THRESHOLDS,
    DEFAULT_WINDOW,
    compute_directed_lag_table,
    compute_hourly_topology_table,
    compute_mlt_hours,
    compute_subsolar_mlon,
    compute_topology_from_corr,
    compute_window_correlation,
    compute_window_correlation_leave_one_peak_out,
    infer_mlon_zero_offset,
)
from .plotting import (
    plot_confounders_and_sensitivity,
    plot_may2024_case_study,
    plot_network_snapshots,
    plot_superposed_epoch,
)
from .stats import (
    compute_pre_vs_far_summary,
    compute_storm_subgroup_by_pre_dst,
    compute_superposed_epoch_table,
    event_bootstrap_ci,
    event_sign_permutation_pvalue,
    fit_train_conditional_residuals,
    run_confounder_control_regressions,
)

LOGGER = logging.getLogger("geomag_physics")


def _rolling_window_summary(arr: np.ndarray, window: int = 12, func: str = "mean") -> np.ndarray:
    """Strictly causal rolling summary over [t - window + 1, t] (requires >= 6 finite values)."""
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(window - 1, n):
        seg = arr[t - window + 1 : t + 1]
        ok = np.isfinite(seg)
        if int(ok.sum()) < max(1, window // 2):
            continue
        vals = seg[ok]
        if func == "mean":
            out[t] = float(np.mean(vals))
        elif func == "min":
            out[t] = float(np.min(vals))
        elif func == "max":
            out[t] = float(np.max(vals))
    return out


def _get_git_commit(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip()
    except Exception:
        return "uncommitted"


def _select_may2024_snapshots(
    case_df: pd.DataFrame,
    dH: np.ndarray,
    mlat: np.ndarray,
    mlon: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    time_arr: np.ndarray,
    threshold: float = 0.7,
) -> tuple[list[dict[str, object]], list[tuple[pd.Timestamp, str]]]:
    """Select 4 physically meaningful phase snapshots from the May 2024 superstorm window."""
    if case_df.empty:
        return [], []

    # Locate first Dst <= -50 crossing inside case_df, main phase peak (min Dst), quiet pre, recovery
    dst_vals = case_df["dst"].to_numpy(dtype=np.float64)
    t_idxs = case_df["t_idx"].to_numpy(dtype=np.int64)
    times = pd.to_datetime(case_df["time_start_utc"])

    finite_mask = np.isfinite(dst_vals)
    if not np.any(finite_mask):
        return [], []

    peak_pos = int(np.nanargmin(dst_vals))
    cross_candidates = np.flatnonzero(finite_mask & (dst_vals <= -50.0))
    cross_pos = int(cross_candidates[0]) if cross_candidates.size > 0 else max(0, peak_pos - 6)

    quiet_pos = max(0, cross_pos - 24)
    pre_pos = max(0, cross_pos - 2)
    recov_pos = min(len(case_df) - 1, peak_pos + 24)

    phases = [
        (quiet_pos, "(a) Reference Pre-Storm", "S1: Ref"),
        (pre_pos, "(b) Pre-Crossing (−2 h)", "S2: Pre"),
        (peak_pos, "(c) Main-Phase Peak", "S3: Peak"),
        (recov_pos, "(d) Recovery (+24 h)", "S4: Recov"),
    ]

    mlon_offset = infer_mlon_zero_offset(lat, lon, mlon)
    snapshots: list[dict[str, object]] = []
    markers: list[tuple[pd.Timestamp, str]] = []

    for pos, label, short_tag in phases:
        ti = int(t_idxs[pos])
        if ti < DEFAULT_WINDOW:
            continue
        win = dH[ti - DEFAULT_WINDOW + 1 : ti + 1]
        wres = compute_window_correlation(win, min_common=DEFAULT_MIN_COMMON)
        sub_mlon = float(compute_subsolar_mlon(np.array([time_arr[ti]]))[0])
        mlt_h = compute_mlt_hours(mlon, sub_mlon, mlon_offset)
        topo = compute_topology_from_corr(wres, mlat=mlat, threshold=threshold, mlt_hours=mlt_h)
        ts_start = times.iloc[pos]
        ts_end = pd.Timestamp(np.datetime64(time_arr[ti] + np.timedelta64(1, "h"), "ns"), tz="UTC")
        snapshots.append(
            {
                "label": label,
                "time_label": ts_end.strftime("%Y-%m-%d %H:00 UTC end"),
                "t_idx": ti,
                "dst": float(dst_vals[pos]),
                "wres": wres,
                "topo": topo,
            }
        )
        markers.append((ts_start, short_tag))

    return snapshots, markers


def run_pipeline(
    data_path: Path,
    out_dir: Path,
    evidence_dir: Path | None = None,
    cond_train_start: str = "2012-01-01T00",
    topology_start: str = "2020-01-01T00",
    test_start: str = "2023-01-01T00",
    test_end: str = "2024-12-31T23",
    n_boot: int = 10000,
    n_perm: int = 10000,
    seed: int = 20261223,
) -> dict[str, object]:
    """Execute the complete geomagnetic network physics verification pipeline."""
    t_wall0 = pytime.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    LOGGER.info("Starting geomag_physics v%s pipeline", __version__)
    LOGGER.info("Loading dataset from %s (allow_pickle=False)", data_path)
    ds = load_hourly_npz(data_path)
    LOGGER.info(
        "Loaded dataset: T=%d hours (%s to %s), N=%d stations, sha256=%s",
        ds.n_times,
        ds.metadata["time_start"],
        ds.metadata["time_end"],
        ds.n_stations,
        ds.metadata["sha256"][:16],
    )

    # 1. Causal horizontal field H and 1-hour backward difference dH
    H = compute_horizontal_H(ds.B)
    dH_raw_causal = compute_hourly_diff(H)
    dH_raw = dH_raw_causal.copy()

    # Honor documented baseline step transitions in sibling hourly_qc_report.json (mask ONLY cross-step 1h diff)
    masked_step_diffs: list[dict[str, str]] = []
    masked_step_t_indices: list[int] = []
    qc_report_path = data_path.parent / "hourly_qc_report.json"
    if qc_report_path.exists():
        try:
            qc_rep = json.loads(qc_report_path.read_text(encoding="utf-8"))
            code_to_idx = {str(c): i for i, c in enumerate(ds.codes)}
            for entry in qc_rep.get("baseline_step_transitions_preserved", []):
                code = str(entry.get("code", ""))
                step_utc = str(entry.get("step_utc", ""))
                if code in code_to_idx and step_utc:
                    s_idx = code_to_idx[code]
                    t_match = np.flatnonzero(ds.time == np.datetime64(step_utc, "h"))
                    if t_match.size == 1:
                        dH_raw[int(t_match[0]), s_idx] = np.nan
                        masked_step_t_indices.append(int(t_match[0]))
                        masked_step_diffs.append({"code": code, "step_utc": step_utc})
            if masked_step_diffs:
                LOGGER.info(
                    "Masked %d documented baseline-step 1h differences from %s: %s",
                    len(masked_step_diffs),
                    qc_report_path.name,
                    masked_step_diffs,
                )
        except Exception as exc:
            LOGGER.warning("Could not parse %s: %s", qc_report_path, exc)

    dH_cmr_mean = apply_common_mode_removal(dH_raw, mode="mean")
    dH_cmr_coslat = apply_common_mode_removal(dH_raw, mlat=ds.mlat, mode="coslat")
    sw = compute_solar_wind_derived(ds.bz, ds.speed, ds.dst)

    # 2. Compute hourly topology from cond_train_start (2012-01-01) through test_end (2024-12-31)
    # so the strict training-period conditional model trains on full Solar Cycle 24 (2012-2021),
    # while retained hourly_topology_2020_2024.csv.gz exports >= topology_start (2020-2024).
    t_comp_start = max(ds.time[0], np.datetime64(cond_train_start, "h"))
    t_comp_end = min(ds.time[-1], np.datetime64(test_end, "h"))
    topo_mask = (ds.time >= t_comp_start) & (ds.time <= t_comp_end)
    topo_indices = np.flatnonzero(topo_mask)
    LOGGER.info(
        "Computing hourly topology for %d hours (%s to %s)...",
        topo_indices.size,
        str(ds.time[topo_indices[0]]),
        str(ds.time[topo_indices[-1]]),
    )

    # Raw & CMR-mean across 2020-2024 (supports downstream SOPHIE substorm validation)
    raw_topo = compute_hourly_topology_table(
        ds.time,
        dH_raw,
        ds.mlat,
        topo_indices,
        window=DEFAULT_WINDOW,
        min_common=DEFAULT_MIN_COMMON,
        thresholds=DEFAULT_THRESHOLDS,
        prefix="raw_",
        mlon=ds.mlon,
        lat=ds.lat,
        lon=ds.lon,
    )
    cmr_topo = compute_hourly_topology_table(
        ds.time,
        dH_cmr_mean,
        ds.mlat,
        topo_indices,
        window=DEFAULT_WINDOW,
        min_common=DEFAULT_MIN_COMMON,
        thresholds=DEFAULT_THRESHOLDS,
        prefix="cmr_",
        mlon=ds.mlon,
        lat=ds.lat,
        lon=ds.lon,
    )

    # Attach physical indices and causal 12h rolling covariates
    hourly_df = raw_topo.merge(
        cmr_topo.drop(columns=["time_start_utc", "time_end_utc"]),
        on="t_idx",
        how="left",
    )

    # Compute CMR-coslat across ALL topo_indices (supports full 2012-2024 causal forecast_features export)
    LOGGER.info("Computing CMR-coslat (r>=0.7) for %d hours...", topo_indices.size)
    cmr_cos_topo = compute_hourly_topology_table(
        ds.time,
        dH_cmr_coslat,
        ds.mlat,
        topo_indices,
        window=DEFAULT_WINDOW,
        min_common=DEFAULT_MIN_COMMON,
        thresholds=(0.7,),
        prefix="cmrcos_",
        mlon=ds.mlon,
        lat=ds.lat,
        lon=ds.lon,
    )
    hourly_df = hourly_df.merge(
        cmr_cos_topo.drop(columns=["time_start_utc", "time_end_utc"]),
        on="t_idx",
        how="left",
    )

    # Export strictly causal 2012-2024 forecast_features.csv.gz (ZERO retrospective step masks, NO labels/future info)
    ff_cols = [
        "t_idx",
        "time_start_utc",
        "time_end_utc",
        "raw_t70_n_active",
        "raw_dh_rms_median",
        "raw_dh_abs_mean",
        "raw_cm_evr",
        "raw_t70_edge_density",
        "raw_t70_cross_lat_norm_density",
        "raw_t70_global_transitivity",
        "raw_t70_mean_clustering",
        "raw_t70_lcc_fraction",
        "cmrcos_t70_edge_density",
    ]
    ff_df = hourly_df[ff_cols].copy()
    if masked_step_t_indices:
        # Recompute ONLY the <=48 hours affected by the 4 retrospective baseline-step masks using strictly causal dH
        affected_set: set[int] = set()
        for t_step in masked_step_t_indices:
            for off in range(0, DEFAULT_WINDOW + 1):
                tt = t_step + off
                if 0 <= tt < ds.n_times:
                    affected_set.add(tt)
        valid_t_set = set(int(x) for x in topo_indices)
        aff_arr = np.array(sorted(affected_set & valid_t_set), dtype=np.int64)
        if aff_arr.size > 0:
            dH_cmrcos_causal = apply_common_mode_removal(dH_raw_causal, mlat=ds.mlat, mode="coslat")
            c_raw = compute_hourly_topology_table(
                ds.time,
                dH_raw_causal,
                ds.mlat,
                aff_arr,
                window=DEFAULT_WINDOW,
                min_common=DEFAULT_MIN_COMMON,
                thresholds=(0.7,),
                prefix="raw_",
                mlon=ds.mlon,
                lat=ds.lat,
                lon=ds.lon,
            )
            c_cos = compute_hourly_topology_table(
                ds.time,
                dH_cmrcos_causal,
                ds.mlat,
                aff_arr,
                window=DEFAULT_WINDOW,
                min_common=DEFAULT_MIN_COMMON,
                thresholds=(0.7,),
                prefix="cmrcos_",
                mlon=ds.mlon,
                lat=ds.lat,
                lon=ds.lon,
            )
            c_upd = c_raw.merge(
                c_cos.drop(columns=["time_start_utc", "time_end_utc"]), on="t_idx", how="left"
            )[ff_cols].set_index("t_idx")
            ff_idx = ff_df.set_index("t_idx")
            ff_idx.update(c_upd)
            ff_df = ff_idx.reset_index()
            LOGGER.info(
                "Recomputed %d step-affected hours without retrospective masks for strictly causal forecast_features.csv.gz",
                aff_arr.size,
            )
    ff_path = out_dir / "forecast_features.csv.gz"
    ff_df.to_csv(ff_path, index=False, compression="gzip")
    LOGGER.info("Saved strictly causal %s (%d rows, %d cols)", ff_path, len(ff_df), len(ff_df.columns))

    # Attach Dst, solar wind, and 12h causal summaries
    dst_12h_min = _rolling_window_summary(ds.dst, 12, "min")
    dst_12h_mean = _rolling_window_summary(ds.dst, 12, "mean")
    bs_12h_mean = _rolling_window_summary(sw["bs"], 12, "mean")
    speed_12h_mean = _rolling_window_summary(ds.speed, 12, "mean")
    pressure_12h_mean = _rolling_window_summary(ds.pressure, 12, "mean")
    ey_12h_mean = _rolling_window_summary(sw["ey"], 12, "mean")

    hourly_df["dst"] = ds.dst[topo_indices]
    hourly_df["bz"] = ds.bz[topo_indices]
    hourly_df["bs"] = sw["bs"][topo_indices]
    hourly_df["speed"] = ds.speed[topo_indices]
    hourly_df["density"] = ds.density[topo_indices]
    hourly_df["pressure"] = ds.pressure[topo_indices]
    hourly_df["ey"] = sw["ey"][topo_indices]
    hourly_df["ddst_1h"] = sw["ddst_1h"][topo_indices]
    hourly_df["ddst_2h"] = sw["ddst_2h"][topo_indices]
    hourly_df["ddst_3h"] = sw["ddst_3h"][topo_indices]
    hourly_df["ddst_6h"] = sw["ddst_6h"][topo_indices]
    hourly_df["dst_12h_min"] = dst_12h_min[topo_indices]
    hourly_df["dst_12h_mean"] = dst_12h_mean[topo_indices]
    hourly_df["bs_12h_mean"] = bs_12h_mean[topo_indices]
    hourly_df["speed_12h_mean"] = speed_12h_mean[topo_indices]
    hourly_df["pressure_12h_mean"] = pressure_12h_mean[topo_indices]
    hourly_df["ey_12h_mean"] = ey_12h_mean[topo_indices]
    # Convenience alias for regression lookup
    hourly_df["dh_rms_median"] = hourly_df["raw_dh_rms_median"]
    hourly_df["cm_evr"] = hourly_df["raw_cm_evr"]

    # Fit strict training-period (< 2022-01-01 UTC) conditional expectation models
    cond_target_metrics = [
        "raw_t70_edge_density",
        "raw_t70_mean_degree",
        "raw_t70_global_transitivity",
        "raw_t70_lcc_fraction",
        "raw_t70_cross_lat_norm_density",
        "raw_t70_nightside_high_density",
        "cmr_t70_edge_density",
        "cmr_t70_cross_lat_norm_density",
    ]
    LOGGER.info("Fitting strict training-period (<2022-01-01) conditional residual models...")
    cond_resid_df, cond_fit_df = fit_train_conditional_residuals(
        hourly_df,
        cond_target_metrics,
        train_end_exclusive="2022-01-01T00:00:00Z",
    )
    hourly_df = hourly_df.merge(cond_resid_df, on="t_idx", how="left")
    cond_fit_df.to_csv(out_dir / "conditional_model_fit.csv", index=False)

    # Save hourly topology (compressed CSV for clean archival covering >= topology_start, e.g. 2020-2024)
    ts_export_start = pd.Timestamp(np.datetime64(topology_start, "ns"), tz="UTC")
    export_df = hourly_df[hourly_df["time_start_utc"] >= ts_export_start].copy()
    topo_csv_gz = out_dir / "hourly_topology_2020_2024.csv.gz"
    export_df.to_csv(topo_csv_gz, index=False, compression="gzip")
    LOGGER.info(
        "Saved %s (%d rows from %s to %s, %d cols)",
        topo_csv_gz,
        len(export_df),
        str(export_df["time_start_utc"].iloc[0]) if not export_df.empty else "N/A",
        str(export_df["time_start_utc"].iloc[-1]) if not export_df.empty else "N/A",
        len(export_df.columns),
    )

    # 3. Independent 2023-2024 event detection (Primary Dst <= -50, Secondary Dst <= -100)
    events_50_all = detect_dst_first_crossings(
        ds.time,
        ds.dst,
        threshold=-50.0,
        prior_hours=24,
        start_time=test_start,
        end_time=test_end,
        bz=ds.bz,
        speed=ds.speed,
        ey=sw["ey"],
    )
    events_100_all = detect_dst_first_crossings(
        ds.time,
        ds.dst,
        threshold=-100.0,
        prior_hours=24,
        start_time=test_start,
        end_time=test_end,
        bz=ds.bz,
        speed=ds.speed,
        ey=sw["ey"],
    )

    events_50_nonov = events_50_all[events_50_all["is_nonoverlap_48h"]].copy()
    events_100_nonov = events_100_all[events_100_all["is_nonoverlap_48h"]].copy()
    LOGGER.info(
        "Detected 2023-2024 events: Dst<=-50: %d total (%d non-overlapping >=48h); "
        "Dst<=-100: %d total (%d non-overlapping >=48h)",
        len(events_50_all),
        len(events_50_nonov),
        len(events_100_all),
        len(events_100_nonov),
    )

    n_act_map = dict(
        zip(
            hourly_df["t_idx"].to_numpy(dtype=np.int64),
            hourly_df["raw_t70_n_active"].fillna(-1).astype(int).to_numpy(),
        )
    )
    all_storm_t = events_50_all["t_idx"].to_numpy(dtype=np.int64)

    controls_50_nonov = match_quiet_controls(
        events_50_nonov,
        ds.time,
        ds.dst,
        all_storm_t_indices=all_storm_t,
        n_active_by_t=n_act_map,
        start_time=test_start,
        end_time=test_end,
    )
    controls_50_all = match_quiet_controls(
        events_50_all,
        ds.time,
        ds.dst,
        all_storm_t_indices=all_storm_t,
        n_active_by_t=n_act_map,
        start_time=test_start,
        end_time=test_end,
    )
    controls_100_nonov = match_quiet_controls(
        events_100_nonov,
        ds.time,
        ds.dst,
        all_storm_t_indices=all_storm_t,
        n_active_by_t=n_act_map,
        start_time=test_start,
        end_time=test_end,
    )
    controls_at_risk_50 = match_at_risk_controls(
        events_50_nonov,
        ds.time,
        ds.dst,
        ds.bz,
        all_storm_t_indices=all_storm_t,
        threshold_nt=-50.0,
        start_time=test_start,
        end_time=test_end,
    )
    controls_at_risk_100 = match_at_risk_controls(
        events_100_nonov,
        ds.time,
        ds.dst,
        ds.bz,
        all_storm_t_indices=events_100_all["t_idx"].to_numpy(dtype=np.int64),
        threshold_nt=-100.0,
        start_time=test_start,
        end_time=test_end,
    )

    events_50_all.to_csv(out_dir / "events_dst50.csv", index=False)
    events_100_all.to_csv(out_dir / "events_dst100.csv", index=False)
    controls_50_nonov.to_csv(out_dir / "controls_dst50_nonoverlap.csv", index=False)
    controls_50_all.to_csv(out_dir / "controls_dst50_all.csv", index=False)
    controls_100_nonov.to_csv(out_dir / "controls_dst100_nonoverlap.csv", index=False)
    controls_at_risk_50.to_csv(out_dir / "controls_at_risk_dst50_nonoverlap.csv", index=False)
    controls_at_risk_100.to_csv(out_dir / "controls_at_risk_dst100_nonoverlap.csv", index=False)

    # 4. Superposed epoch analysis (-24..+24 h)
    core_metrics = [
        "dst",
        "bz",
        "bs",
        "speed",
        "pressure",
        "ey",
        "ddst_3h",
        "raw_dh_rms_median",
        "raw_cm_evr",
        "raw_t70_n_active",
        "raw_t70_mean_degree",
        "raw_t70_edge_density",
        "raw_t70_global_transitivity",
        "raw_t70_mean_clustering",
        "raw_t70_lcc_fraction",
        "raw_t70_cross_lat_edge_frac",
        "raw_t70_cross_lat_norm_density",
        "raw_t70_high_rest_edge_frac",
        "raw_t70_high_rest_norm_density",
        "raw_t70_nightside_high_density",
        "raw_t70_dayside_high_density",
        "raw_t70_density_hh",
        "raw_t70_density_ll",
        "raw_t70_cross_lat_enrichment",
        "raw_t70_mean_valid_corr",
        "raw_t60_edge_density",
        "raw_t60_cross_lat_norm_density",
        "raw_t60_lcc_fraction",
        "raw_t80_edge_density",
        "raw_t80_cross_lat_norm_density",
        "raw_t80_lcc_fraction",
        "cmr_t70_mean_degree",
        "cmr_t70_edge_density",
        "cmr_t70_global_transitivity",
        "cmr_t70_mean_clustering",
        "cmr_t70_lcc_fraction",
        "cmr_t70_cross_lat_edge_frac",
        "cmr_t70_cross_lat_norm_density",
        "cmr_t70_high_rest_norm_density",
        "cmr_t70_nightside_high_density",
        "cmr_t60_edge_density",
        "cmr_t80_edge_density",
        "cmrcos_t70_edge_density",
        "cmrcos_t70_cross_lat_norm_density",
        "cmrcos_t70_lcc_fraction",
        "raw_t70_edge_density_cond_resid",
        "raw_t70_mean_degree_cond_resid",
        "raw_t70_global_transitivity_cond_resid",
        "raw_t70_lcc_fraction_cond_resid",
        "raw_t70_cross_lat_norm_density_cond_resid",
        "raw_t70_nightside_high_density_cond_resid",
        "cmr_t70_edge_density_cond_resid",
        "cmr_t70_cross_lat_norm_density_cond_resid",
    ]

    LOGGER.info("Running superposed epoch analysis (-24..+24h)...")
    sea_50_nonov = compute_superposed_epoch_table(
        hourly_df, events_50_nonov, controls_50_nonov, core_metrics, n_boot=min(n_boot, 5000), seed=seed
    )
    sea_100_nonov = compute_superposed_epoch_table(
        hourly_df, events_100_nonov, controls_100_nonov, core_metrics, n_boot=min(n_boot, 5000), seed=seed + 100
    )
    sea_50_nonov.to_csv(out_dir / "superposed_epoch_dst50_nonoverlap.csv", index=False)
    sea_100_nonov.to_csv(out_dir / "superposed_epoch_dst100_nonoverlap.csv", index=False)

    # 5. Pre-crossing (-3..-1h) vs Far-Pre (-24..-15h) statistical tests + sensitivity
    LOGGER.info("Running event-level bootstrap & sign-permutation tests...")
    sum_50_nonov, det_50_nonov = compute_pre_vs_far_summary(
        hourly_df,
        events_50_nonov,
        controls_50_nonov,
        core_metrics,
        pre_lags=(-3, -2, -1),
        far_lags=tuple(range(-24, -14)),
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
        label="dst50_nonoverlap",
    )
    sum_50_all, _ = compute_pre_vs_far_summary(
        hourly_df,
        events_50_all,
        controls_50_all,
        core_metrics,
        pre_lags=(-3, -2, -1),
        far_lags=tuple(range(-24, -14)),
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 1000,
        label="dst50_all_events",
    )
    sum_50_far13, _ = compute_pre_vs_far_summary(
        hourly_df,
        events_50_nonov,
        controls_50_nonov,
        core_metrics,
        pre_lags=(-3, -2, -1),
        far_lags=tuple(range(-24, -12)),
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 2000,
        label="dst50_nonoverlap_far24_13",
    )
    sum_100_nonov, det_100_nonov = compute_pre_vs_far_summary(
        hourly_df,
        events_100_nonov,
        controls_100_nonov,
        core_metrics,
        pre_lags=(-3, -2, -1),
        far_lags=tuple(range(-24, -14)),
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 3000,
        label="dst100_nonoverlap",
    )
    sum_50_at_risk, _ = compute_pre_vs_far_summary(
        hourly_df,
        events_50_nonov,
        controls_at_risk_50,
        core_metrics,
        pre_lags=(-3, -2, -1),
        far_lags=tuple(range(-24, -14)),
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 3500,
        label="dst50_nonoverlap_vs_at_risk",
    )
    sum_100_at_risk, _ = compute_pre_vs_far_summary(
        hourly_df,
        events_100_nonov,
        controls_at_risk_100,
        core_metrics,
        pre_lags=(-3, -2, -1),
        far_lags=tuple(range(-24, -14)),
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 3700,
        label="dst100_nonoverlap_vs_at_risk",
    )
    subgroup_df = compute_storm_subgroup_by_pre_dst(
        hourly_df,
        events_50_nonov,
        controls_50_nonov,
        [
            "dst",
            "raw_t70_edge_density",
            "raw_t70_cross_lat_norm_density",
            "raw_t70_lcc_fraction",
            "cmr_t70_edge_density",
            "cmr_t70_cross_lat_norm_density",
            "raw_t70_edge_density_cond_resid",
        ],
        dst_split_nt=-20.0,
        n_boot=min(n_boot, 5000),
        seed=seed + 4000,
    )

    summary_all = pd.concat(
        [
            sum_50_nonov,
            sum_50_at_risk,
            sum_50_all,
            sum_50_far13,
            sum_100_nonov,
            sum_100_at_risk,
            subgroup_df,
        ],
        ignore_index=True,
    )
    summary_all.to_csv(out_dir / "summary_statistics.csv", index=False)
    det_50_nonov.to_csv(out_dir / "event_level_details_dst50.csv", index=False)
    det_100_nonov.to_csv(out_dir / "event_level_details_dst100.csv", index=False)

    # 6. Confounder-control regressions (Dst level/trend, Solar Wind, Amplitude/CM EVR)
    LOGGER.info("Running confounder-control regressions...")
    reg_metrics = [
        "raw_t70_edge_density",
        "raw_t70_mean_degree",
        "raw_t70_global_transitivity",
        "raw_t70_lcc_fraction",
        "raw_t70_cross_lat_norm_density",
        "raw_t70_cross_lat_edge_frac",
        "raw_t70_nightside_high_density",
        "cmr_t70_edge_density",
        "cmr_t70_cross_lat_norm_density",
        "cmr_t70_lcc_fraction",
        "cmrcos_t70_edge_density",
        "cmrcos_t70_cross_lat_norm_density",
    ]
    reg_50 = run_confounder_control_regressions(
        hourly_df, events_50_nonov, controls_50_nonov, reg_metrics, label="dst50_nonoverlap"
    )
    reg_100 = run_confounder_control_regressions(
        hourly_df, events_100_nonov, controls_100_nonov, reg_metrics, label="dst100_nonoverlap"
    )
    reg_df = pd.concat([reg_50, reg_100], ignore_index=True)
    reg_df.to_csv(out_dir / "confounder_regressions.csv", index=False)

    # 7. 1-2h directed lag diagnostics (strictly statistical temporal precedence, NO causal energy claim)
    LOGGER.info("Computing 1-2h directed lag diagnostics on storm and control epochs...")
    lag_t_set: set[int] = set()
    for t_c in np.concatenate(
        [
            events_50_nonov["t_idx"].to_numpy(dtype=np.int64),
            controls_50_nonov.loc[controls_50_nonov["matched"] == True, "control_t_idx"].to_numpy(dtype=np.int64),  # noqa: E712
        ]
    ):
        for off in range(-24, 25):
            tt = int(t_c) + off
            if 0 <= tt < ds.n_times:
                lag_t_set.add(tt)
    lag_t_sorted = np.array(sorted(lag_t_set), dtype=np.int64)
    if lag_t_sorted.size > 0:
        lag_raw = compute_directed_lag_table(
            ds.time, dH_raw, ds.mlat, lag_t_sorted, lags=(1, 2), prefix="raw_"
        )
        lag_cmr = compute_directed_lag_table(
            ds.time, dH_cmr_mean, ds.mlat, lag_t_sorted, lags=(1, 2), prefix="cmr_"
        )
        lag_hourly = lag_raw.merge(
            lag_cmr.drop(columns=["time_start_utc", "time_end_utc"]), on="t_idx", how="left"
        )
        lag_metrics = [
            "raw_lag1_mean_r_h2l",
            "raw_lag1_mean_r_l2h",
            "raw_lag1_asym_mean_r",
            "raw_lag2_mean_r_h2l",
            "raw_lag2_mean_r_l2h",
            "raw_lag2_asym_mean_r",
            "raw_lag1_dens_h2l_t50",
            "raw_lag1_dens_l2h_t50",
            "raw_lag1_asym_dens_t50",
            "raw_lag1_asym_dens_t70",
            "cmr_lag1_mean_r_h2l",
            "cmr_lag1_mean_r_l2h",
            "cmr_lag1_asym_mean_r",
            "cmr_lag2_mean_r_h2l",
            "cmr_lag2_mean_r_l2h",
            "cmr_lag2_asym_mean_r",
            "cmr_lag1_asym_dens_t50",
            "cmr_lag1_asym_dens_t70",
        ]
        lag_summary, _ = compute_pre_vs_far_summary(
            lag_hourly,
            events_50_nonov,
            controls_50_nonov,
            lag_metrics,
            pre_lags=(-3, -2, -1),
            far_lags=tuple(range(-24, -14)),
            n_boot=min(n_boot, 5000),
            n_perm=min(n_perm, 5000),
            seed=seed + 5000,
            label="dst50_nonoverlap_lag",
        )
        lag_summary.to_csv(out_dir / "directed_lag_diagnostics.csv", index=False)
    else:
        lag_summary = pd.DataFrame()

    # 7b. Post-hoc fixed common-station sensitivity (>=90% 3-component coverage in 2012-21, 2022, 2023-24)
    # Strictly post-hoc sensitivity to test whether changing active station count (e.g. 2023 vs 2024)
    # explains the network response; primary analysis uses all dynamic stations (68).
    m_12_21 = (ds.time >= np.datetime64("2012-01-01T00", "h")) & (
        ds.time <= np.datetime64("2021-12-31T23", "h")
    )
    m_22 = (ds.time >= np.datetime64("2022-01-01T00", "h")) & (
        ds.time <= np.datetime64("2022-12-31T23", "h")
    )
    m_23_24 = (ds.time >= np.datetime64("2023-01-01T00", "h")) & (
        ds.time <= np.datetime64("2024-12-31T23", "h")
    )
    b_all_finite = np.all(np.isfinite(ds.B), axis=2)  # (T, N)
    fixed_cov_mask = np.ones(ds.n_stations, dtype=bool)
    for split_m in (m_12_21, m_22, m_23_24):
        if np.any(split_m):
            cov = b_all_finite[split_m].mean(axis=0)
            fixed_cov_mask &= cov >= 0.90
    fixed_idx = np.flatnonzero(fixed_cov_mask)
    fixed_codes = [str(ds.codes[i]) for i in fixed_idx]
    fixed_mlat = ds.mlat[fixed_idx]
    fixed_sens_df = pd.DataFrame()
    fixed_pair_stats: dict[str, object] = {
        "n_stations": int(fixed_idx.size),
        "codes": fixed_codes,
        "n_high_abs_mlat_ge_60": int(np.sum(np.isfinite(fixed_mlat) & (np.abs(fixed_mlat) >= 60.0))),
        "n_low_abs_mlat_lt_40": int(np.sum(np.isfinite(fixed_mlat) & (np.abs(fixed_mlat) < 40.0))),
    }
    if fixed_idx.size >= 3 and lag_t_sorted.size > 0:
        # Collect all needed epoch hours across dst50 (quiet + at-risk) and dst100 (quiet)
        fix_t_set = set(int(x) for x in lag_t_sorted)
        for ctrl_extra in (controls_at_risk_50, controls_100_nonov):
            for tc in ctrl_extra.loc[ctrl_extra["matched"] == True, "control_t_idx"].to_numpy(dtype=np.int64):  # noqa: E712
                for off in range(-24, 25):
                    tt = int(tc) + off
                    if 0 <= tt < ds.n_times:
                        fix_t_set.add(tt)
        for te in events_100_nonov["t_idx"].to_numpy(dtype=np.int64):
            for off in range(-24, 25):
                tt = int(te) + off
                if 0 <= tt < ds.n_times:
                    fix_t_set.add(tt)
        fix_t_arr = np.array(sorted(fix_t_set), dtype=np.int64)

        LOGGER.info(
            "Running fixed common-station (>=90%% 3-comp coverage) sensitivity on %d stations (%d epoch hours)...",
            fixed_idx.size,
            fix_t_arr.size,
        )
        dH_fix_raw = dH_raw[:, fixed_idx]
        dH_fix_cmr = apply_common_mode_removal(dH_fix_raw, mode="mean")
        fix_raw_topo = compute_hourly_topology_table(
            ds.time,
            dH_fix_raw,
            fixed_mlat,
            fix_t_arr,
            window=DEFAULT_WINDOW,
            min_common=DEFAULT_MIN_COMMON,
            thresholds=(0.7,),
            prefix="fixraw_",
            mlon=ds.mlon[fixed_idx],
            lat=ds.lat[fixed_idx],
            lon=ds.lon[fixed_idx],
        )
        fix_cmr_topo = compute_hourly_topology_table(
            ds.time,
            dH_fix_cmr,
            fixed_mlat,
            fix_t_arr,
            window=DEFAULT_WINDOW,
            min_common=DEFAULT_MIN_COMMON,
            thresholds=(0.7,),
            prefix="fixcmr_",
            mlon=ds.mlon[fixed_idx],
            lat=ds.lat[fixed_idx],
            lon=ds.lon[fixed_idx],
        )
        fix_hourly = fix_raw_topo.merge(
            fix_cmr_topo.drop(columns=["time_start_utc", "time_end_utc"]), on="t_idx", how="left"
        )
        fixed_pair_stats.update(
            {
                "mean_n_active_epoch": round(float(fix_hourly["fixraw_t70_n_active"].mean()), 2),
                "mean_n_possible_edges_epoch": round(
                    float(fix_hourly["fixraw_t70_n_possible_edges"].mean()), 2
                ),
                "mean_n_possible_hl_epoch": round(
                    float(fix_hourly["fixraw_t70_n_possible_hl"].mean()), 2
                ),
                "mean_n_possible_hrest_epoch": round(
                    float(fix_hourly["fixraw_t70_n_possible_hrest"].mean()), 2
                ),
            }
        )
        fix_metrics = [
            "fixraw_t70_n_active",
            "fixraw_t70_n_possible_edges",
            "fixraw_t70_n_possible_hl",
            "fixraw_t70_mean_degree",
            "fixraw_t70_edge_density",
            "fixraw_t70_global_transitivity",
            "fixraw_t70_lcc_fraction",
            "fixraw_t70_cross_lat_norm_density",
            "fixraw_t70_high_rest_norm_density",
            "fixraw_t70_nightside_high_density",
            "fixcmr_t70_edge_density",
            "fixcmr_t70_cross_lat_norm_density",
            "fixcmr_t70_lcc_fraction",
        ]
        f50_q, _ = compute_pre_vs_far_summary(
            fix_hourly,
            events_50_nonov,
            controls_50_nonov,
            fix_metrics,
            n_boot=min(n_boot, 5000),
            n_perm=min(n_perm, 5000),
            seed=seed + 6000,
            label="dst50_nonoverlap_fixed_cov90_vs_quiet",
        )
        f50_ar, _ = compute_pre_vs_far_summary(
            fix_hourly,
            events_50_nonov,
            controls_at_risk_50,
            fix_metrics,
            n_boot=min(n_boot, 5000),
            n_perm=min(n_perm, 5000),
            seed=seed + 6200,
            label="dst50_nonoverlap_fixed_cov90_vs_at_risk",
        )
        f100_q, _ = compute_pre_vs_far_summary(
            fix_hourly,
            events_100_nonov,
            controls_100_nonov,
            fix_metrics,
            n_boot=min(n_boot, 5000),
            n_perm=min(n_perm, 5000),
            seed=seed + 6400,
            label="dst100_nonoverlap_fixed_cov90_vs_quiet",
        )
        fixed_sens_df = pd.concat([f50_q, f50_ar, f100_q], ignore_index=True)
        fixed_sens_df.to_csv(out_dir / "fixed_station_sensitivity.csv", index=False)

    # 7c. At-risk matching covariate balance (before/after) & strict-caliper subset (complete & |dDst|<=10, |ddDst2h|<=5, |dBs|<=3)
    LOGGER.info("Computing at-risk matching covariate balance and strict-caliper subset...")
    bal_primary = compute_at_risk_matching_balance(
        events_50_nonov,
        controls_at_risk_50,
        ds.time,
        ds.dst,
        ds.bz,
        all_storm_t,
        threshold_nt=-50.0,
        start_time=test_start,
        end_time=test_end,
        stage_label="primary_49pair",
    )
    # (a) Existing 49 pairs filtered to strict caliper + complete covariates
    ar_c = controls_at_risk_50.copy()
    ar_complete = (
        (ar_c["matched"] == True)  # noqa: E712
        & np.isfinite(ar_c["event_dst_m1"])
        & np.isfinite(ar_c["control_dst_m1"])
        & np.isfinite(ar_c["event_ddst_2h"])
        & np.isfinite(ar_c["control_ddst_2h"])
        & np.isfinite(ar_c["event_bs_pre3"])
        & np.isfinite(ar_c["control_bs_pre3"])
    )
    ar_in_caliper = (
        ar_complete
        & (np.abs(ar_c["event_dst_m1"] - ar_c["control_dst_m1"]) <= 10.0)
        & (np.abs(ar_c["event_ddst_2h"] - ar_c["control_ddst_2h"]) <= 5.0)
        & (np.abs(ar_c["event_bs_pre3"] - ar_c["control_bs_pre3"]) <= 3.0)
    )
    n_existing_strict = int(ar_in_caliper.sum())
    controls_existing_strict = ar_c[ar_in_caliper].copy()

    # (b) Dedicated strict hard-caliper re-matching over all non-event hours
    controls_at_risk_strict = match_at_risk_controls_strict(
        events_50_nonov,
        ds.time,
        ds.dst,
        ds.bz,
        all_storm_t_indices=all_storm_t,
        threshold_nt=-50.0,
        start_time=test_start,
        end_time=test_end,
        max_abs_dst_diff=10.0,
        max_abs_ddst2h_diff=5.0,
        max_abs_bs_diff=3.0,
    )
    controls_at_risk_strict.to_csv(out_dir / "controls_at_risk_strict_dst50.csv", index=False)
    n_rematched_strict = int((controls_at_risk_strict["matched"] == True).sum())  # noqa: E712

    bal_strict = compute_at_risk_matching_balance(
        events_50_nonov,
        controls_at_risk_strict,
        ds.time,
        ds.dst,
        ds.bz,
        all_storm_t,
        threshold_nt=-50.0,
        start_time=test_start,
        end_time=test_end,
        stage_label="strict_caliper_rematched",
    )
    bal_all = pd.concat(
        [
            bal_primary,
            bal_strict[bal_strict["stage"] == "after_matching_strict_caliper_rematched"],
        ],
        ignore_index=True,
    )
    bal_all.to_csv(out_dir / "at_risk_matching_balance.csv", index=False)

    strict_metrics = [
        "dst",
        "ddst_2h",
        "bs",
        "raw_t70_edge_density",
        "raw_t70_cross_lat_norm_density",
        "raw_t70_lcc_fraction",
        "cmr_t70_edge_density",
        "cmr_t70_cross_lat_norm_density",
        "raw_t70_edge_density_cond_resid",
    ]
    strict_parts = []
    if n_existing_strict > 0:
        ev_sub = events_50_nonov[events_50_nonov["event_id"].isin(controls_existing_strict["event_id"])]
        s_ex, _ = compute_pre_vs_far_summary(
            hourly_df,
            ev_sub,
            controls_existing_strict,
            strict_metrics,
            n_boot=min(n_boot, 5000),
            n_perm=min(n_perm, 5000),
            seed=seed + 7000,
            label=f"at_risk_existing_strict_subset_n{n_existing_strict}",
        )
        strict_parts.append(s_ex)
    if n_rematched_strict > 0:
        s_re, _ = compute_pre_vs_far_summary(
            hourly_df,
            events_50_nonov,
            controls_at_risk_strict,
            strict_metrics,
            n_boot=min(n_boot, 5000),
            n_perm=min(n_perm, 5000),
            seed=seed + 7200,
            label=f"at_risk_rematched_strict_caliper_n{n_rematched_strict}",
        )
        strict_parts.append(s_re)
    strict_sum_df = pd.concat(strict_parts, ignore_index=True) if strict_parts else pd.DataFrame()
    strict_sum_df.to_csv(out_dir / "at_risk_strict_summary.csv", index=False)
    LOGGER.info(
        "At-risk strict caliper (|dDst|<=10, |ddDst2h|<=5, |dBs|<=3, complete): "
        "%d/%d existing pairs qualify; %d/%d matched via dedicated strict re-matching",
        n_existing_strict,
        len(events_50_nonov),
        n_rematched_strict,
        len(events_50_nonov),
    )

    # 7d. Single-jump leave-1-peak-hour-out (L1O) mechanism check on 49 quiet & 49 at-risk pairs
    # Removes the 1 hour with max network median(|dH|) on common time axis -> 11h window, >=9 common valid, r>=0.7
    l1o_t_set: set[int] = set()
    for t_c in np.concatenate(
        [
            events_50_nonov["t_idx"].to_numpy(dtype=np.int64),
            controls_50_nonov.loc[controls_50_nonov["matched"] == True, "control_t_idx"].to_numpy(dtype=np.int64),  # noqa: E712
            controls_at_risk_50.loc[controls_at_risk_50["matched"] == True, "control_t_idx"].to_numpy(dtype=np.int64),  # noqa: E712
        ]
    ):
        for off in list(range(-24, -14)) + [-3, -2, -1]:
            tt = int(t_c) + off
            if 0 <= tt < ds.n_times:
                l1o_t_set.add(tt)
    l1o_t_arr = np.array(sorted(l1o_t_set), dtype=np.int64)
    l1o_summary_df = pd.DataFrame()
    if l1o_t_arr.size > 0:
        LOGGER.info(
            "Running leave-1-peak-hour-out (11h, >=9 common, r>=0.7) mechanism check on %d epoch hours...",
            l1o_t_arr.size,
        )
        l1o_rows = []
        for t in l1o_t_arr:
            ti = int(t)
            if ti < DEFAULT_WINDOW:
                continue
            win_r = dH_raw[ti - DEFAULT_WINDOW + 1 : ti + 1]
            wres_r, drop_s, drop_med = compute_window_correlation_leave_one_peak_out(
                win_r, min_common=9
            )
            topo_r = compute_topology_from_corr(wres_r, mlat=ds.mlat, threshold=0.7)

            # Drop the SAME peak-jump hour on the common time axis for CMR-mean as well
            win_c = dH_cmr_mean[ti - DEFAULT_WINDOW + 1 : ti + 1]
            keep_mask = np.arange(DEFAULT_WINDOW) != drop_s
            wres_c = compute_window_correlation(win_c[keep_mask], min_common=9)
            topo_c = compute_topology_from_corr(wres_c, mlat=ds.mlat, threshold=0.7)

            l1o_rows.append(
                {
                    "t_idx": ti,
                    "l1o_dropped_median_abs_dh": drop_med,
                    "l1o_raw_t70_edge_density": topo_r["edge_density"],
                    "l1o_raw_t70_cross_lat_norm_density": topo_r["cross_lat_norm_density"],
                    "l1o_raw_t70_lcc_fraction": topo_r["lcc_fraction"],
                    "l1o_cmr_t70_edge_density": topo_c["edge_density"],
                    "l1o_cmr_t70_cross_lat_norm_density": topo_c["cross_lat_norm_density"],
                }
            )
        l1o_df = pd.DataFrame(l1o_rows).merge(
            hourly_df[
                [
                    "t_idx",
                    "raw_t70_edge_density",
                    "raw_t70_cross_lat_norm_density",
                    "raw_t70_lcc_fraction",
                    "cmr_t70_edge_density",
                    "cmr_t70_cross_lat_norm_density",
                ]
            ],
            on="t_idx",
            how="left",
        )
        # Direct hour-level difference (L1O minus Original) for exact same-sample paired comparison
        for base_m in (
            "raw_t70_edge_density",
            "raw_t70_cross_lat_norm_density",
            "raw_t70_lcc_fraction",
            "cmr_t70_edge_density",
            "cmr_t70_cross_lat_norm_density",
        ):
            l1o_df[f"diff_l1o_minus_orig_{base_m}"] = l1o_df[f"l1o_{base_m}"] - l1o_df[base_m]

        l1o_metrics = [
            "raw_t70_edge_density",
            "l1o_raw_t70_edge_density",
            "diff_l1o_minus_orig_raw_t70_edge_density",
            "raw_t70_cross_lat_norm_density",
            "l1o_raw_t70_cross_lat_norm_density",
            "diff_l1o_minus_orig_raw_t70_cross_lat_norm_density",
            "raw_t70_lcc_fraction",
            "l1o_raw_t70_lcc_fraction",
            "diff_l1o_minus_orig_raw_t70_lcc_fraction",
            "cmr_t70_edge_density",
            "l1o_cmr_t70_edge_density",
            "diff_l1o_minus_orig_cmr_t70_edge_density",
            "cmr_t70_cross_lat_norm_density",
            "l1o_cmr_t70_cross_lat_norm_density",
            "diff_l1o_minus_orig_cmr_t70_cross_lat_norm_density",
        ]
        l1o_q, _ = compute_pre_vs_far_summary(
            l1o_df,
            events_50_nonov,
            controls_50_nonov,
            l1o_metrics,
            n_boot=min(n_boot, 5000),
            n_perm=min(n_perm, 5000),
            seed=seed + 8000,
            label="dst50_49pair_quiet_l1o",
        )
        l1o_ar, _ = compute_pre_vs_far_summary(
            l1o_df,
            events_50_nonov,
            controls_at_risk_50,
            l1o_metrics,
            n_boot=min(n_boot, 5000),
            n_perm=min(n_perm, 5000),
            seed=seed + 8200,
            label="dst50_49pair_at_risk_l1o",
        )
        l1o_summary_df = pd.concat([l1o_q, l1o_ar], ignore_index=True)
        l1o_summary_df.to_csv(out_dir / "single_jump_leave1out_sensitivity.csv", index=False)

    # 8. May 2024 G5 Superstorm Case Study
    may_start = pd.Timestamp("2024-05-09T00:00:00Z")
    may_end = pd.Timestamp("2024-05-14T00:00:00Z")
    case_df = hourly_df[
        (hourly_df["time_start_utc"] >= may_start) & (hourly_df["time_start_utc"] <= may_end)
    ].copy()
    case_df.to_csv(out_dir / "may2024_hourly.csv", index=False)

    # 9. Publication-grade Figures (PDF + 300 DPI PNG)
    LOGGER.info("Generating publication figures (vector PDF + 300 DPI PNG)...")
    fig_paths: dict[str, dict[str, str]] = {}

    snapshots, snap_markers = _select_may2024_snapshots(
        case_df, dH_raw, ds.mlat, ds.mlon, ds.lat, ds.lon, ds.time, threshold=0.7
    )
    if snapshots:
        fig_paths["fig1_network_snapshots"] = plot_network_snapshots(
            snapshots, ds.lon, ds.lat, ds.mlat, fig_dir, threshold=0.7
        )
        # Export Fig 1 snapshot node, edge, and raw-count CSVs (for Chinese redraw; no raw B/H observations)
        snap_node_rows = []
        snap_edge_rows = []
        snap_sum_rows = []
        abs_mlat_all = np.abs(ds.mlat)
        for s_num, snap in enumerate(snapshots, start=1):
            ti = int(snap["t_idx"])
            ts_s = pd.Timestamp(np.datetime64(ds.time[ti], "ns"), tz="UTC")
            ts_e = pd.Timestamp(np.datetime64(ds.time[ti] + np.timedelta64(1, "h"), "ns"), tz="UTC")
            wres_s = snap["wres"]
            topo_s = snap["topo"]
            adj_s = wres_s.valid_pair & (wres_s.corr >= 0.7)
            deg_s = adj_s.sum(axis=1)
            act_map = {int(orig_i): int(pos_i) for pos_i, orig_i in enumerate(wres_s.active_idx)}

            for i_st in range(ds.n_stations):
                am = abs_mlat_all[i_st]
                band = "high_ge60" if am >= 60.0 else ("low_lt40" if am < 40.0 else "mid_40_60")
                is_act = i_st in act_map
                snap_node_rows.append(
                    {
                        "snapshot_id": f"S{s_num}",
                        "snapshot_label": snap["label"],
                        "t_idx": ti,
                        "time_start_utc": ts_s,
                        "time_end_utc": ts_e,
                        "code": str(ds.codes[i_st]),
                        "is_active": is_act,
                        "degree_t70": int(deg_s[act_map[i_st]]) if is_act else 0,
                        "lat": float(ds.lat[i_st]),
                        "lon": float(ds.lon[i_st]),
                        "mlat": float(ds.mlat[i_st]),
                        "mlon": float(ds.mlon[i_st]),
                        "mlat_band": band,
                    }
                )

            iu, ju = np.where(np.triu(adj_s, k=1))
            for a_i, b_i in zip(iu, ju):
                orig_u = int(wres_s.active_idx[a_i])
                orig_v = int(wres_s.active_idx[b_i])
                au, av = abs_mlat_all[orig_u], abs_mlat_all[orig_v]
                is_hl = bool((au >= 60.0 and av < 40.0) or (av >= 60.0 and au < 40.0))
                is_hr = bool((au >= 60.0 and av < 60.0) or (av >= 60.0 and au < 60.0))
                snap_edge_rows.append(
                    {
                        "snapshot_id": f"S{s_num}",
                        "snapshot_label": snap["label"],
                        "t_idx": ti,
                        "time_start_utc": ts_s,
                        "time_end_utc": ts_e,
                        "code_u": str(ds.codes[orig_u]),
                        "code_v": str(ds.codes[orig_v]),
                        "pearson_r": float(wres_s.corr[a_i, b_i]),
                        "is_cross_lat_hl": is_hl,
                        "is_high_rest": is_hr,
                    }
                )

            snap_sum_rows.append(
                {
                    "snapshot_id": f"S{s_num}",
                    "snapshot_label": snap["label"],
                    "t_idx": ti,
                    "time_start_utc": ts_s,
                    "time_end_utc": ts_e,
                    "dst_nt": float(snap["dst"]),
                    "n_active": int(topo_s["n_active"]),
                    "n_high": int(topo_s["n_high"]),
                    "n_low": int(topo_s["n_low"]),
                    "n_possible_edges": int(topo_s["n_possible_edges"]),
                    "n_edges_t70": int(topo_s["n_edges"]),
                    "edge_density_t70": float(topo_s["edge_density"]),
                    "n_possible_hl": int(topo_s["n_possible_hl"]),
                    "n_edges_hl_t70": int(topo_s["n_edges_hl"]),
                    "cross_lat_norm_density_t70": float(topo_s["cross_lat_norm_density"]),
                    "cross_lat_edge_frac_t70": float(topo_s["cross_lat_edge_frac"]),
                    "global_transitivity_t70": float(topo_s["global_transitivity"]),
                    "mean_clustering_t70": float(topo_s["mean_clustering"]),
                    "lcc_fraction_t70": float(topo_s["lcc_fraction"]),
                }
            )
        pd.DataFrame(snap_node_rows).to_csv(out_dir / "snapshot_nodes.csv", index=False)
        pd.DataFrame(snap_edge_rows).to_csv(out_dir / "snapshot_edges.csv", index=False)
        pd.DataFrame(snap_sum_rows).to_csv(out_dir / "snapshot_summary.csv", index=False)
    if not sea_50_nonov.empty:
        fig_paths["fig2_superposed_epoch"] = plot_superposed_epoch(
            sea_50_nonov,
            sea_100_nonov if not sea_100_nonov.empty else None,
            n_events_50=int((controls_50_nonov["matched"] == True).sum()),  # noqa: E712
            n_events_100=int((controls_100_nonov["matched"] == True).sum()),  # noqa: E712
            out_dir=fig_dir,
        )
    if not summary_all.empty and not reg_df.empty:
        fig_paths["fig3_confounders_and_sensitivity"] = plot_confounders_and_sensitivity(
            summary_all, reg_df, lag_summary, fig_dir
        )
    if not case_df.empty:
        fig_paths["fig4_may2024_case_study"] = plot_may2024_case_study(
            case_df, snap_markers, fig_dir
        )

    # 10. Provenance & Manifest
    mlon_offset = infer_mlon_zero_offset(ds.lat, ds.lon, ds.mlon)
    abs_mlat = np.abs(ds.mlat)
    manifest: dict[str, object] = {
        "module": "study/physics",
        "package_version": __version__,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(pytime.monotonic() - t_wall0, 2),
        "git_commit": _get_git_commit(Path(__file__).resolve().parents[2]),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
        "dataset": ds.metadata,
        "baseline_step_1h_diffs_masked": masked_step_diffs,
        "station_bands": {
            "total": ds.n_stations,
            "high_abs_mlat_ge_60": int(np.sum(np.isfinite(abs_mlat) & (abs_mlat >= 60.0))),
            "mid_40_to_60": int(np.sum(np.isfinite(abs_mlat) & (abs_mlat >= 40.0) & (abs_mlat < 60.0))),
            "low_abs_mlat_lt_40": int(np.sum(np.isfinite(abs_mlat) & (abs_mlat < 40.0))),
            "inferred_mlon_zero_offset_deg": round(mlon_offset, 3),
        },
        "fixed_cov90_posthoc_sensitivity": fixed_pair_stats,
        "conventions": {
            "time_start_utc": "Original hourly interval start time[t] covering [t, t+1h)",
            "time_end_utc": "Causal release timestamp time[t] + 1h (available after full hour completes)",
            "network_window": "12 consecutive hourly differences dH[t-11..t] from 13 H samples H[t-12..t]",
            "correlation": "Exact pairwise-deleted Pearson r >= threshold, >= 10 common valid pairs, var > 1e-12",
            "thresholds": list(DEFAULT_THRESHOLDS),
            "nightside_high_bin": "Fixed equal-weight bin: |MLAT| >= 60 deg AND MLT in [18, 6) h at interval midpoint UT+0.5h; NaN when 0 valid pairs",
            "pre_window_lags_h": [-3, -2, -1],
            "far_pre_baseline_lags_h": list(range(-24, -14)),
            "far_pre_sensitivity_lags_h": list(range(-24, -12)),
            "nonoverlap_separation_h": 48,
        },
        "event_counts_2023_2024": {
            "dst50_all": int(len(events_50_all)),
            "dst50_all_dst_m1_le_m30": int(events_50_all["dst_m1_le_m30"].sum())
            if not events_50_all.empty
            else 0,
            "dst50_all_falling_m3_to_m1": int(events_50_all["dst_falling_m3_to_m1"].sum())
            if not events_50_all.empty
            else 0,
            "dst50_nonoverlap_48h": int(len(events_50_nonov)),
            "dst50_nonoverlap_matched_quiet": int((controls_50_nonov["matched"] == True).sum()),  # noqa: E712
            "dst50_nonoverlap_matched_at_risk": int((controls_at_risk_50["matched"] == True).sum()),  # noqa: E712
            "dst50_at_risk_existing_strict_caliper": n_existing_strict,
            "dst50_at_risk_rematched_strict_caliper": n_rematched_strict,
            "dst50_nonoverlap_dst_m1_le_m30": int(events_50_nonov["dst_m1_le_m30"].sum())
            if not events_50_nonov.empty
            else 0,
            "dst50_nonoverlap_falling_m3_to_m1": int(events_50_nonov["dst_falling_m3_to_m1"].sum())
            if not events_50_nonov.empty
            else 0,
            "dst100_all": int(len(events_100_all)),
            "dst100_nonoverlap_48h": int(len(events_100_nonov)),
            "dst100_nonoverlap_matched_quiet": int((controls_100_nonov["matched"] == True).sum()),  # noqa: E712
            "dst100_nonoverlap_matched_at_risk": int((controls_at_risk_100["matched"] == True).sum()),  # noqa: E712
        },
        "figures": fig_paths,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Wrote manifest to %s", manifest_path)

    # 11. Mirror deliverables to evidence/physics (excluding any raw data)
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        ev_fig_dir = evidence_dir / "figures"
        ev_fig_dir.mkdir(parents=True, exist_ok=True)

        for csv_name in (
            "events_dst50.csv",
            "events_dst100.csv",
            "controls_dst50_nonoverlap.csv",
            "controls_dst50_all.csv",
            "controls_dst100_nonoverlap.csv",
            "controls_at_risk_dst50_nonoverlap.csv",
            "controls_at_risk_dst100_nonoverlap.csv",
            "controls_at_risk_strict_dst50.csv",
            "at_risk_matching_balance.csv",
            "at_risk_strict_summary.csv",
            "single_jump_leave1out_sensitivity.csv",
            "conditional_model_fit.csv",
            "hourly_topology_2020_2024.csv.gz",
            "forecast_features.csv.gz",
            "superposed_epoch_dst50_nonoverlap.csv",
            "superposed_epoch_dst100_nonoverlap.csv",
            "summary_statistics.csv",
            "event_level_details_dst50.csv",
            "event_level_details_dst100.csv",
            "confounder_regressions.csv",
            "directed_lag_diagnostics.csv",
            "fixed_station_sensitivity.csv",
            "may2024_hourly.csv",
            "snapshot_nodes.csv",
            "snapshot_edges.csv",
            "snapshot_summary.csv",
            "manifest.json",
            "run.log",
        ):
            src = out_dir / csv_name
            if src.exists():
                shutil.copy2(src, evidence_dir / csv_name)

        for fig_file in fig_dir.glob("*"):
            if fig_file.suffix in (".pdf", ".png"):
                shutil.copy2(fig_file, ev_fig_dir / fig_file.name)

        module_root = Path(__file__).resolve().parents[2]
        for doc_name in ("README.md", "METHODS.md", "DIRECTED_LAG_CARD.md"):
            doc_src = module_root / doc_name
            if doc_src.exists():
                shutil.copy2(doc_src, evidence_dir / doc_name)

        # Mirror clean runnable source package & lockfiles (strictly excluding .venv, .git, raw data)
        ev_code_dir = evidence_dir / "code"
        if ev_code_dir.exists():
            shutil.rmtree(ev_code_dir)
        ev_code_dir.mkdir(parents=True, exist_ok=True)
        for sub_dir in ("src", "scripts", "tests"):
            src_sub = module_root / sub_dir
            if src_sub.exists():
                shutil.copytree(
                    src_sub,
                    ev_code_dir / sub_dir,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.npz"),
                )
        for meta_file in ("pyproject.toml", "uv.lock", ".python-version", "README.md", "METHODS.md", "DIRECTED_LAG_CARD.md"):
            mf = module_root / meta_file
            if mf.exists():
                shutil.copy2(mf, ev_code_dir / meta_file)

        LOGGER.info("Copied deliverable tables, figures, runnable code, and metadata to %s", evidence_dir)

    LOGGER.info("Pipeline completed in %.2f s", pytime.monotonic() - t_wall0)
    return manifest
