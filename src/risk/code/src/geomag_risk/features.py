"""Strictly causal feature engineering, split isolation, eligibility, labels, and event catalog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .data_io import LoadedInputs

DST_THRESHOLD_NT = -50.0
QUIET_LOOKBACK_HOURS = 24
HORIZON_HOURS = 3
SPLIT_HEAD_EMBARGO_HOURS = 36
SPLIT_TAIL_EMBARGO_HOURS = 3

SOLAR_WIND_VARS = ("bs", "speed", "density", "pressure", "ey")

MODEL_A_COLS: tuple[str, ...] = (
    "dst_t",
    "dst_diff_1h",
    "dst_diff_3h",
    "dst_diff_6h",
    "dst_min_12h",
    "bs_t",
    "bs_mean_3h",
    "bs_max_3h",
    "bs_mean_12h",
    "bs_max_12h",
    "speed_t",
    "speed_mean_3h",
    "speed_max_3h",
    "speed_mean_12h",
    "speed_max_12h",
    "density_t",
    "density_mean_3h",
    "density_max_3h",
    "density_mean_12h",
    "density_max_12h",
    "pressure_t",
    "pressure_mean_3h",
    "pressure_max_3h",
    "pressure_mean_12h",
    "pressure_max_12h",
    "ey_t",
    "ey_mean_3h",
    "ey_max_3h",
    "ey_mean_12h",
    "ey_max_12h",
)

MODEL_B_EXTRA_COLS: tuple[str, ...] = (
    "raw_t70_n_active_t",
    "raw_dh_rms_median_t",
    "raw_dh_abs_mean_t",
    "raw_cm_evr_t",
)

NETWORK_BASE_COLS: tuple[str, ...] = (
    "raw_t70_edge_density",
    "raw_t70_cross_lat_norm_density",
    "raw_t70_global_transitivity",
    "raw_t70_lcc_fraction",
    "cmrcos_t70_edge_density",
)

MODEL_C_EXTRA_COLS: tuple[str, ...] = tuple(
    col
    for base in NETWORK_BASE_COLS
    for col in (f"{base}_t", f"{base}_diff_3h")
)

MODEL_B_COLS: tuple[str, ...] = MODEL_A_COLS + MODEL_B_EXTRA_COLS
MODEL_C_COLS: tuple[str, ...] = MODEL_B_COLS + MODEL_C_EXTRA_COLS

NESTED_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "A": MODEL_A_COLS,
    "B": MODEL_B_COLS,
    "C": MODEL_C_COLS,
}

SPLIT_YEAR_RANGES: dict[str, tuple[int, int]] = {
    "train": (2012, 2021),
    "val": (2022, 2022),
    "test": (2023, 2024),
}


@dataclass(frozen=True)
class FeatureMetadata:
    name: str
    tier: str  # "A", "B", "C"
    source: str
    formula: str
    lookback_hours: str
    unit: str


def get_feature_metadata() -> list[FeatureMetadata]:
    """Return exact provenance, formula, lookback window, and unit for every continuous feature."""
    meta: list[FeatureMetadata] = [
        FeatureMetadata("dst_t", "A", "hourly_qc.npz:dst", "Dst(t)", "[t]", "nT"),
        FeatureMetadata("dst_diff_1h", "A", "hourly_qc.npz:dst", "Dst(t) - Dst(t-1)", "[t-1, t]", "nT"),
        FeatureMetadata("dst_diff_3h", "A", "hourly_qc.npz:dst", "Dst(t) - Dst(t-3)", "[t-3, t]", "nT"),
        FeatureMetadata("dst_diff_6h", "A", "hourly_qc.npz:dst", "Dst(t) - Dst(t-6)", "[t-6, t]", "nT"),
        FeatureMetadata("dst_min_12h", "A", "hourly_qc.npz:dst", "min(Dst[t-11..t])", "[t-11, t]", "nT"),
    ]
    sw_info = {
        "bs": ("hourly_qc.npz:bz", "Bs = max(0, -Bz)", "nT"),
        "speed": ("hourly_qc.npz:speed", "V (solar wind flow speed)", "km/s"),
        "density": ("hourly_qc.npz:density", "n (proton density)", "cm^-3"),
        "pressure": ("hourly_qc.npz:pressure", "P (flow dynamic pressure)", "nPa"),
        "ey": ("hourly_qc.npz:bz,speed", "Ey = V * max(0, -Bz) * 0.001", "mV/m"),
    }
    for v, (src, desc, unit) in sw_info.items():
        meta.append(FeatureMetadata(f"{v}_t", "A", src, f"{desc} at t", "[t]", unit))
        meta.append(FeatureMetadata(f"{v}_mean_3h", "A", src, f"mean({v}[t-2..t])", "[t-2, t]", unit))
        meta.append(FeatureMetadata(f"{v}_max_3h", "A", src, f"max({v}[t-2..t])", "[t-2, t]", unit))
        meta.append(FeatureMetadata(f"{v}_mean_12h", "A", src, f"mean({v}[t-11..t])", "[t-11, t]", unit))
        meta.append(FeatureMetadata(f"{v}_max_12h", "A", src, f"max({v}[t-11..t])", "[t-11, t]", unit))

    meta.extend(
        [
            FeatureMetadata(
                "raw_t70_n_active_t",
                "B",
                "evidence/physics/forecast_features.csv.gz:raw_t70_n_active",
                "Active stations |V_t| in 12h rolling dH window (>=10 finite, var>1e-12)",
                "[t-12, t]",
                "count",
            ),
            FeatureMetadata(
                "raw_dh_rms_median_t",
                "B",
                "evidence/physics/forecast_features.csv.gz:raw_dh_rms_median",
                "Cross-station median of 12h std(dH_i)",
                "[t-12, t]",
                "nT",
            ),
            FeatureMetadata(
                "raw_dh_abs_mean_t",
                "B",
                "evidence/physics/forecast_features.csv.gz:raw_dh_abs_mean",
                "Cross-station mean of 12h mean(|dH_i|)",
                "[t-12, t]",
                "nT",
            ),
            FeatureMetadata(
                "raw_cm_evr_t",
                "B",
                "evidence/physics/forecast_features.csv.gz:raw_cm_evr",
                "Spatial common-mode explained variance ratio Var(mean_i dH_i) / mean_i Var(dH_i)",
                "[t-12, t]",
                "ratio",
            ),
        ]
    )

    net_desc = {
        "raw_t70_edge_density": "Positive-correlation (r>=0.7) edge density |E_t|/|P_valid(t)|",
        "raw_t70_cross_lat_norm_density": "Cross-latitude (|MLAT|>=60 <-> <40 deg) possible-edge normalized density",
        "raw_t70_global_transitivity": "Global transitivity 3*triangles/connected_triples (r>=0.7)",
        "raw_t70_lcc_fraction": "Largest connected component fraction |C_max|/|V_t| (r>=0.7)",
        "cmrcos_t70_edge_density": "Coslat common-mode-removed positive-correlation (r>=0.7) edge density",
    }
    for base, desc in net_desc.items():
        meta.append(
            FeatureMetadata(
                f"{base}_t",
                "C",
                f"evidence/physics/forecast_features.csv.gz:{base}",
                f"{desc} at t",
                "[t-12, t]",
                "dimensionless [0,1]",
            )
        )
        meta.append(
            FeatureMetadata(
                f"{base}_diff_3h",
                "C",
                f"evidence/physics/forecast_features.csv.gz:{base}",
                f"{base}(t) - {base}(t-3)",
                "[t-15, t]",
                "dimensionless [-1,1]",
            )
        )
    return meta


def _lag_diff_continuous(arr: np.ndarray, lag: int) -> np.ndarray:
    """Compute arr[t] - arr[t - lag] directly on the continuous hourly grid (NaN for t < lag)."""
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    out[lag:] = arr[lag:] - arr[:-lag]
    return out


def _rolling_stat_continuous(arr: np.ndarray, window: int, stat: str) -> np.ndarray:
    """Strictly causal stateless rolling window [t - window + 1 .. t] on the continuous hourly grid.

    Uses exact local window views (zero running-sum floating-point carryover from earlier history)
    and never drops missing timestamps before windowing. Returns NaN when t < window - 1 or
    when all observations in the window are NaN.
    """
    a = np.asarray(arr, dtype=np.float64)
    n = a.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out

    win = np.lib.stride_tricks.sliding_window_view(a, window_shape=window)  # (n - window + 1, window)
    finite = np.isfinite(win)
    counts = finite.sum(axis=1)
    has_any = counts > 0

    if stat == "mean":
        sums = np.where(finite, win, 0.0).sum(axis=1)
        vals = np.full(win.shape[0], np.nan, dtype=np.float64)
        vals[has_any] = sums[has_any] / counts[has_any]
    elif stat == "min":
        filled = np.where(finite, win, np.inf)
        vals = np.where(has_any, np.min(filled, axis=1), np.nan)
    elif stat == "max":
        filled = np.where(finite, win, -np.inf)
        vals = np.where(has_any, np.max(filled, axis=1), np.nan)
    else:
        raise ValueError(f"Unknown rolling stat: {stat}")

    out[window - 1 :] = vals
    return out


def build_continuous_feature_frame(inputs: LoadedInputs) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Construct the full 113,976-hour continuous feature/label table and historical event catalog.

    All lags, differences, rolling statistics, eligibility masks, and labels are computed
    directly on the continuous 1-hour UTC grid BEFORE any split slicing or eligibility filtering.
    """
    n_times = int(inputs.time.shape[0])
    dst = inputs.dst
    bz = inputs.bz
    speed = inputs.speed
    density = inputs.density
    pressure = inputs.pressure
    ff = inputs.forecast_features

    # Derived completed solar wind quantities (NaN propagates strictly)
    bs = np.where(np.isfinite(bz), np.maximum(0.0, -bz), np.nan)
    ey = np.where(np.isfinite(speed) & np.isfinite(bs), speed * bs * 0.001, np.nan)

    data: dict[str, Any] = {
        "t_idx": np.arange(n_times, dtype=np.int64),
        "time_start_utc": pd.to_datetime(inputs.time, utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "time_end_utc": pd.to_datetime(inputs.time_end, utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "year": pd.to_datetime(inputs.time).year.to_numpy(dtype=np.int32),
    }

    # --- Model A: Historical Dst ---
    data["dst_t"] = dst.copy()
    data["dst_diff_1h"] = _lag_diff_continuous(dst, 1)
    data["dst_diff_3h"] = _lag_diff_continuous(dst, 3)
    data["dst_diff_6h"] = _lag_diff_continuous(dst, 6)
    data["dst_min_12h"] = _rolling_stat_continuous(dst, 12, "min")

    # --- Model A: Completed Solar Wind (current, past 3h/12h mean & peak) ---
    sw_map = {
        "bs": bs,
        "speed": speed,
        "density": density,
        "pressure": pressure,
        "ey": ey,
    }
    for name in SOLAR_WIND_VARS:
        arr = sw_map[name]
        data[f"{name}_t"] = arr.copy()
        data[f"{name}_mean_3h"] = _rolling_stat_continuous(arr, 3, "mean")
        data[f"{name}_max_3h"] = _rolling_stat_continuous(arr, 3, "max")
        data[f"{name}_mean_12h"] = _rolling_stat_continuous(arr, 12, "mean")
        data[f"{name}_max_12h"] = _rolling_stat_continuous(arr, 12, "max")

    # --- Model B: Active stations, amplitude (median/mean), spatial common-mode EVR ---
    data["raw_t70_n_active_t"] = ff["raw_t70_n_active"].to_numpy(dtype=np.float64)
    data["raw_dh_rms_median_t"] = ff["raw_dh_rms_median"].to_numpy(dtype=np.float64)
    data["raw_dh_abs_mean_t"] = ff["raw_dh_abs_mean"].to_numpy(dtype=np.float64)
    data["raw_cm_evr_t"] = ff["raw_cm_evr"].to_numpy(dtype=np.float64)

    # --- Model C: Macroscopic network metrics (current and 3h difference) ---
    for base in NETWORK_BASE_COLS:
        arr = ff[base].to_numpy(dtype=np.float64)
        data[f"{base}_t"] = arr.copy()
        data[f"{base}_diff_3h"] = _lag_diff_continuous(arr, 3)

    # --- Split assignment & strict head>=36h / tail>=3h embargo ---
    years = data["year"]
    split_arr = np.full(n_times, "", dtype=object)
    in_eval_window = np.zeros(n_times, dtype=bool)
    boundary_status = np.full(n_times, "ok", dtype=object)
    split_bounds: dict[str, dict[str, Any]] = {}

    for sname, (y0, y1) in SPLIT_YEAR_RANGES.items():
        idx = np.flatnonzero((years >= y0) & (years <= y1))
        s0, s1 = int(idx[0]), int(idx[-1])
        split_arr[s0 : s1 + 1] = sname
        head_end = s0 + SPLIT_HEAD_EMBARGO_HOURS  # exclusive
        tail_start = s1 - SPLIT_TAIL_EMBARGO_HOURS + 1  # inclusive of tail embargo
        boundary_status[s0:head_end] = "head_embargo_36h"
        boundary_status[tail_start : s1 + 1] = "tail_embargo_3h"
        in_eval_window[head_end:tail_start] = True
        split_bounds[sname] = {
            "start_idx": s0,
            "end_idx": s1,
            "eval_start_idx": head_end,
            "eval_end_idx": tail_start - 1,
            "n_total_hours": int(s1 - s0 + 1),
            "n_head_embargo_hours": int(SPLIT_HEAD_EMBARGO_HOURS),
            "n_tail_embargo_hours": int(SPLIT_TAIL_EMBARGO_HOURS),
            "n_eval_window_hours": int(tail_start - head_end),
            "calendar_start_utc": str(inputs.time[s0]),
            "calendar_end_utc": str(inputs.time[s1]),
            "eval_issue_start_utc": str(inputs.time[head_end]),
            "eval_issue_end_utc": str(inputs.time[tail_start - 1]),
        }

    # --- Eligibility & 3-hour first-crossing label on continuous grid ---
    # At completed hour t, eligible iff all 24 completed hours Dst[t-23 .. t] are finite and > -50 nT.
    # Label y(t) = 1 iff eligible AND all Dst[t+1 .. t+3] finite AND min(Dst[t+1..t+3]) <= -50 nT.
    quiet_24h_eligible = np.zeros(n_times, dtype=bool)
    horizon_complete = np.zeros(n_times, dtype=bool)
    y_3h_cross50 = np.zeros(n_times, dtype=np.int8)
    first_cross_idx = np.full(n_times, -1, dtype=np.int64)
    lead_to_event_start_h = np.full(n_times, -1, dtype=np.int8)
    lead_to_event_end_h = np.full(n_times, -1, dtype=np.int8)

    for t in range(QUIET_LOOKBACK_HOURS - 1, n_times):
        past24 = dst[t - (QUIET_LOOKBACK_HOURS - 1) : t + 1]
        if np.all(np.isfinite(past24)) and np.all(past24 > DST_THRESHOLD_NT):
            quiet_24h_eligible[t] = True
        if t + HORIZON_HOURS < n_times:
            fut3 = dst[t + 1 : t + 1 + HORIZON_HOURS]
            if np.all(np.isfinite(fut3)):
                horizon_complete[t] = True
                if quiet_24h_eligible[t]:
                    hits = np.flatnonzero(fut3 <= DST_THRESHOLD_NT)
                    if hits.size > 0:
                        k = int(hits[0]) + 1  # 1, 2, or 3
                        y_3h_cross50[t] = 1
                        first_cross_idx[t] = t + k
                        lead_to_event_start_h[t] = k - 1  # 0, 1, or 2
                        lead_to_event_end_h[t] = k  # 1, 2, or 3

    is_eligible_eval = in_eval_window & quiet_24h_eligible & horizon_complete

    data["split"] = split_arr
    data["boundary_status"] = boundary_status
    data["in_eval_window"] = in_eval_window
    data["quiet_24h_eligible"] = quiet_24h_eligible
    data["horizon_complete"] = horizon_complete
    data["is_eligible_eval"] = is_eligible_eval
    data["y_3h_cross50"] = np.where(is_eligible_eval, y_3h_cross50, -1).astype(np.int8)
    data["event_cross_idx"] = np.where(is_eligible_eval & (y_3h_cross50 == 1), first_cross_idx, -1).astype(np.int64)
    data["label_lead_to_start_h"] = np.where(
        is_eligible_eval & (y_3h_cross50 == 1), lead_to_event_start_h, -1
    ).astype(np.int8)
    data["label_lead_to_end_h"] = np.where(
        is_eligible_eval & (y_3h_cross50 == 1), lead_to_event_end_h, -1
    ).astype(np.int8)

    df = pd.DataFrame(data)

    # --- Historical crossing catalog (ALL 2012-2024 crossings, window counts, boundary audit) ---
    raw_down_crossings = [
        int(e)
        for e in range(1, n_times)
        if np.isfinite(dst[e]) and dst[e] <= DST_THRESHOLD_NT and np.isfinite(dst[e - 1]) and dst[e - 1] > DST_THRESHOLD_NT
    ]

    catalog_rows: list[dict[str, Any]] = []
    event_id = 0
    for e in range(n_times):
        if not (np.isfinite(dst[e]) and dst[e] <= DST_THRESHOLD_NT):
            continue
        if e < QUIET_LOOKBACK_HOURS:
            # Insufficient 24h history at start of 2012
            is_q24 = False
            reason = "boundary_dataset_start_lt_24h"
        else:
            prev24 = dst[e - QUIET_LOOKBACK_HOURS : e]
            if not (np.all(np.isfinite(prev24)) and np.all(prev24 > DST_THRESHOLD_NT)):
                continue
            is_q24 = True
            reason = "evaluable"

        event_id += 1
        sp = str(split_arr[e])
        s_info = split_bounds[sp]
        # Candidate positive issue hours are t in {e-3, e-2, e-1}
        cand_ts = [e - 3, e - 2, e - 1]
        eval_pos_ts = [
            t
            for t in cand_ts
            if 0 <= t < n_times
            and bool(is_eligible_eval[t])
            and int(y_3h_cross50[t]) == 1
            and int(first_cross_idx[t]) == e
            and str(split_arr[t]) == sp
        ]
        # Why might a candidate window be excluded?
        excluded_reasons: list[str] = []
        for t in cand_ts:
            if t < 0 or t >= n_times:
                excluded_reasons.append(f"t={t}:out_of_bounds")
            elif str(split_arr[t]) != sp:
                excluded_reasons.append(f"t={t}:cross_split")
            elif not bool(in_eval_window[t]):
                excluded_reasons.append(f"t={t}:{boundary_status[t]}")
            elif not bool(quiet_24h_eligible[t]):
                excluded_reasons.append(f"t={t}:prior_24h_had_dst_le_m50")
        if len(eval_pos_ts) == 0 and is_q24:
            reason = "unevaluable_due_to_split_boundary"
        elif not is_q24:
            reason = "unevaluable_insufficient_24h_history"

        catalog_rows.append(
            {
                "event_id": event_id,
                "split": sp,
                "cross_idx": int(e),
                "cross_time_start_utc": str(pd.to_datetime(inputs.time[e], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")),
                "cross_time_end_utc": str(pd.to_datetime(inputs.time_end[e], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")),
                "dst_at_cross_nt": float(dst[e]),
                "dst_m1_nt": float(dst[e - 1]) if e >= 1 else np.nan,
                "dst_m3_nt": float(dst[e - 3]) if e >= 3 else np.nan,
                "is_24h_quiet_first_crossing": bool(is_q24),
                "n_positive_windows_in_split": int(len(eval_pos_ts)),
                "positive_window_t_indices": ";".join(str(x) for x in eval_pos_ts),
                "is_evaluable_in_split": bool(len(eval_pos_ts) > 0),
                "evaluation_status": reason,
                "excluded_candidate_windows": ";".join(excluded_reasons),
            }
        )

    event_catalog = pd.DataFrame(catalog_rows)

    # Also check -100 nT crossing counts strictly to document why -100 model is omitted
    cross100_counts: dict[str, int] = {}
    for sname, (y0, y1) in SPLIT_YEAR_RANGES.items():
        s0, s1 = split_bounds[sname]["start_idx"], split_bounds[sname]["end_idx"]
        cnt100 = 0
        for e in range(max(QUIET_LOOKBACK_HOURS, s0), s1 + 1):
            if np.isfinite(dst[e]) and dst[e] <= -100.0:
                p24 = dst[e - QUIET_LOOKBACK_HOURS : e]
                if np.all(np.isfinite(p24)) and np.all(p24 > -100.0):
                    cnt100 += 1
        cross100_counts[sname] = cnt100

    # Summary audit dict
    split_summary: dict[str, Any] = {}
    for sname in ("train", "val", "test"):
        sub = df[df["split"] == sname]
        ev_sub = event_catalog[event_catalog["split"] == sname]
        n_el = int(sub["is_eligible_eval"].sum())
        n_pos = int((sub["y_3h_cross50"] == 1).sum())
        n_neg = int((sub["y_3h_cross50"] == 0).sum())
        win_dist = ev_sub["n_positive_windows_in_split"].value_counts().sort_index().to_dict()
        split_summary[sname] = {
            **split_bounds[sname],
            "n_boundary_excluded_hours": int((~sub["in_eval_window"]).sum()),
            "n_boundary_excluded_that_were_quiet24": int((~sub["in_eval_window"] & sub["quiet_24h_eligible"]).sum()),
            "n_ineligible_in_eval_window": int((sub["in_eval_window"] & ~sub["is_eligible_eval"]).sum()),
            "n_eligible_eval_hours": n_el,
            "n_positive_windows": n_pos,
            "n_negative_windows": n_neg,
            "base_rate": float(n_pos / n_el) if n_el > 0 else np.nan,
            "n_24h_quiet_crossings_total": int(len(ev_sub)),
            "n_24h_quiet_crossings_evaluable": int(ev_sub["is_evaluable_in_split"].sum()),
            "n_24h_quiet_crossings_unevaluable_boundary": int((~ev_sub["is_evaluable_in_split"]).sum()),
            "positive_windows_per_event_dist": {str(k): int(v) for k, v in win_dist.items()},
            "dst100_24h_quiet_crossings": int(cross100_counts[sname]),
        }

    audit = {
        "dst_threshold_nt": DST_THRESHOLD_NT,
        "quiet_lookback_hours": QUIET_LOOKBACK_HOURS,
        "horizon_hours": HORIZON_HOURS,
        "head_embargo_hours": SPLIT_HEAD_EMBARGO_HOURS,
        "tail_embargo_hours": SPLIT_TAIL_EMBARGO_HOURS,
        "total_raw_downward_crossings_2012_2024": int(len(raw_down_crossings)),
        "total_24h_quiet_first_crossings_2012_2024": int(len(event_catalog)),
        "splits": split_summary,
    }
    return df, event_catalog, audit
