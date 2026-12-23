"""Independent 2023-2024 Dst storm event detection and matched quiet control selection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ts_utc(t_val: np.datetime64) -> pd.Timestamp:
    return pd.Timestamp(np.datetime64(t_val, "ns"), tz="UTC")


def _circular_doy_diff(doy_a: int, doy_b: int) -> int:
    diff = abs(int(doy_a) - int(doy_b))
    return min(diff, 366 - diff)


def detect_dst_first_crossings(
    time: np.ndarray,
    dst: np.ndarray,
    threshold: float = -50.0,
    prior_hours: int = 24,
    start_time: str = "2023-01-01T00",
    end_time: str = "2024-12-31T23",
    pre_buffer_hours: int = 36,
    post_buffer_hours: int = 24,
    min_separation_hours: int = 48,
    bz: np.ndarray | None = None,
    speed: np.ndarray | None = None,
    ey: np.ndarray | None = None,
) -> pd.DataFrame:
    """Detect Dst first-crossing events: Dst[t0] <= threshold and all prior 24h > threshold.

    Parameters
    ----------
    time : datetime64[h] array of shape (T,)
    dst : float array of shape (T,)
    threshold : Dst crossing threshold in nT (e.g., -50.0 primary, -100.0 secondary)
    prior_hours : consecutive hours strictly before t0 that must be finite and > threshold
    start_time, end_time : test-period bounds (UTC interval start inclusive)
    pre_buffer_hours : required available history before t0 (24h epoch + 12h rolling window = 36h)
    post_buffer_hours : required available future after t0 (+24h epoch)
    min_separation_hours : minimum separation for strictly non-overlapping [-24, +24] windows (48h)
    """
    n_t = int(time.shape[0])
    t_start_bound = np.datetime64(start_time, "h")
    t_end_bound = np.datetime64(end_time, "h")

    in_period = (time >= t_start_bound) & (time <= t_end_bound)
    cand_indices = np.flatnonzero(in_period)

    rows: list[dict[str, object]] = []
    last_raw_t: int | None = None
    last_kept_48_t: int | None = None
    last_kept_60_t: int | None = None

    for ti in cand_indices:
        t0 = int(ti)
        if t0 < max(prior_hours, pre_buffer_hours) or (t0 + post_buffer_hours) >= n_t:
            continue
        if not (np.isfinite(dst[t0]) and dst[t0] <= threshold):
            continue
        prior_slice = dst[t0 - prior_hours : t0]
        if not (np.all(np.isfinite(prior_slice)) and np.all(prior_slice > threshold)):
            continue

        ts_start = _ts_utc(time[t0])
        ts_end = _ts_utc(time[t0] + np.timedelta64(1, "h"))
        in_strict_interior = bool(
            (time[t0 - pre_buffer_hours] >= t_start_bound)
            and (time[t0 + post_buffer_hours] <= t_end_bound)
        )

        hours_since_prev = (t0 - last_raw_t) if last_raw_t is not None else np.nan
        overlaps_prev_48h = bool(last_raw_t is not None and (t0 - last_raw_t) < min_separation_hours)

        is_nonoverlap_48h = bool(
            last_kept_48_t is None or (t0 - last_kept_48_t) >= min_separation_hours
        )
        if is_nonoverlap_48h:
            last_kept_48_t = t0

        is_nonoverlap_60h = bool(last_kept_60_t is None or (t0 - last_kept_60_t) >= 60)
        if is_nonoverlap_60h:
            last_kept_60_t = t0

        last_raw_t = t0

        # Physical state diagnostics around t0
        post_dst = dst[t0 : t0 + post_buffer_hours + 1]
        if np.any(np.isfinite(post_dst)):
            dst_min_0_24 = float(np.nanmin(post_dst))
            dst_min_lag = int(np.nanargmin(post_dst))
        else:
            dst_min_0_24 = np.nan
            dst_min_lag = -1

        pre3_dst = dst[t0 - 3 : t0]  # lags -3, -2, -1
        far_dst = dst[t0 - 24 : t0 - 14]  # lags -24..-15
        dst_mean_pre3 = float(np.nanmean(pre3_dst)) if np.any(np.isfinite(pre3_dst)) else np.nan
        dst_mean_far = float(np.nanmean(far_dst)) if np.any(np.isfinite(far_dst)) else np.nan
        dst_drop_pre_vs_far = (
            dst_mean_pre3 - dst_mean_far
            if (np.isfinite(dst_mean_pre3) and np.isfinite(dst_mean_far))
            else np.nan
        )
        dst_slope_3h = (
            float(dst[t0 - 1] - dst[t0 - 4])
            if (np.isfinite(dst[t0 - 1]) and np.isfinite(dst[t0 - 4]))
            else np.nan
        )
        dst_m3 = float(dst[t0 - 3])
        dst_m2 = float(dst[t0 - 2])
        dst_m1 = float(dst[t0 - 1])
        dst_0 = float(dst[t0])
        ddst_m3_to_m1 = (
            float(dst_m1 - dst_m3) if (np.isfinite(dst_m1) and np.isfinite(dst_m3)) else np.nan
        )
        dst_m1_le_m30 = bool(np.isfinite(dst_m1) and dst_m1 <= -30.0)
        dst_falling_m3_to_m1 = bool(np.isfinite(ddst_m3_to_m1) and ddst_m3_to_m1 < 0.0)
        dst_already_falling = bool(
            (np.isfinite(ddst_m3_to_m1) and ddst_m3_to_m1 < 0.0)
            or (np.isfinite(dst_slope_3h) and dst_slope_3h < 0.0)
        )

        row: dict[str, object] = {
            "event_id": len(rows) + 1,
            "threshold_nt": float(threshold),
            "t_idx": t0,
            "time_start_utc": ts_start,
            "time_end_utc": ts_end,
            "year": int(ts_start.year),
            "doy": int(ts_start.dayofyear),
            "ut_hour": int(ts_start.hour),
            "in_strict_test_interior": in_strict_interior,
            "hours_since_prev_event": hours_since_prev,
            "overlaps_prev_48h": overlaps_prev_48h,
            "is_nonoverlap_48h": is_nonoverlap_48h,
            "is_nonoverlap_60h": is_nonoverlap_60h,
            "dst_m3": dst_m3,
            "dst_m2": dst_m2,
            "dst_m1": dst_m1,
            "dst_0": dst_0,
            "dst_at_t0": dst_0,
            "dst_at_t_minus_1": dst_m1,
            "ddst_m3_to_m1": ddst_m3_to_m1,
            "dst_m1_le_m30": dst_m1_le_m30,
            "dst_falling_m3_to_m1": dst_falling_m3_to_m1,
            "dst_min_0_24": dst_min_0_24,
            "dst_min_lag_h": dst_min_lag,
            "dst_mean_pre3_1": dst_mean_pre3,
            "dst_mean_far24_15": dst_mean_far,
            "dst_change_pre_minus_far": dst_drop_pre_vs_far,
            "dst_slope_m4_to_m1": dst_slope_3h,
            "dst_already_falling_pre": dst_already_falling,
        }
        if bz is not None:
            seg = bz[t0 - 6 : t0]
            row["bz_min_m6_to_m1"] = float(np.nanmin(seg)) if np.any(np.isfinite(seg)) else np.nan
        if speed is not None:
            seg = speed[t0 - 6 : t0]
            row["speed_max_m6_to_m1"] = float(np.nanmax(seg)) if np.any(np.isfinite(seg)) else np.nan
        if ey is not None:
            seg = ey[t0 - 3 : t0]
            row["ey_mean_pre3_1"] = float(np.nanmean(seg)) if np.any(np.isfinite(seg)) else np.nan

        rows.append(row)

    columns = [
        "event_id",
        "threshold_nt",
        "t_idx",
        "time_start_utc",
        "time_end_utc",
        "year",
        "doy",
        "ut_hour",
        "in_strict_test_interior",
        "hours_since_prev_event",
        "overlaps_prev_48h",
        "is_nonoverlap_48h",
        "is_nonoverlap_60h",
        "dst_m3",
        "dst_m2",
        "dst_m1",
        "dst_0",
        "dst_at_t0",
        "dst_at_t_minus_1",
        "ddst_m3_to_m1",
        "dst_m1_le_m30",
        "dst_falling_m3_to_m1",
        "dst_min_0_24",
        "dst_min_lag_h",
        "dst_mean_pre3_1",
        "dst_mean_far24_15",
        "dst_change_pre_minus_far",
        "dst_slope_m4_to_m1",
        "dst_already_falling_pre",
    ]
    if bz is not None:
        columns.append("bz_min_m6_to_m1")
    if speed is not None:
        columns.append("speed_max_m6_to_m1")
    if ey is not None:
        columns.append("ey_mean_pre3_1")

    return pd.DataFrame(rows, columns=columns)


def match_quiet_controls(
    events_df: pd.DataFrame,
    time: np.ndarray,
    dst: np.ndarray,
    all_storm_t_indices: np.ndarray | list[int] | None = None,
    n_active_by_t: dict[int, int] | None = None,
    start_time: str = "2023-01-01T00",
    end_time: str = "2024-12-31T23",
    pre_buffer_hours: int = 36,
    post_buffer_hours: int = 24,
    max_doy_diff: int = 45,
    quiet_dst_min: float = -20.0,
    fallback_quiet_dst_min: float = -30.0,
    max_abs_dst: float = 40.0,
    storm_exclusion_hours: int = 72,
    min_control_separation_hours: int = 48,
) -> pd.DataFrame:
    """Deterministically match each storm event to a unique same-UT, same-season quiet control.

    Matching rules (strictly within the test period start_time..end_time):
    1. Exact UT hour match: UT(t_c) == UT(t_0).
    2. Same season: circular |DOY(t_c) - DOY(t_0)| <= max_doy_diff (default 45 days).
    3. Undisturbed over entire [t_c - 36, t_c + 24] window:
       - All Dst finite
       - Tier 1 (preferred): min(Dst) > quiet_dst_min (-20 nT) and max(|Dst|) < max_abs_dst (40 nT)
       - Tier 2 (fallback if no Tier 1 exists): min(Dst) > fallback_quiet_dst_min (-30 nT) and max(|Dst|) < 50 nT
    4. No overlap with any storm event: |t_c - t_storm| >= storm_exclusion_hours (72h).
    5. Non-overlapping matched controls: |t_c - t_prev_ctrl| >= min_control_separation_hours (48h).
    6. Deterministic tie-breaking: (quiet_tier, abs_doy_diff, station_count_diff, abs_year_diff, t_c).
    """
    columns = [
        "event_id",
        "event_t_idx",
        "event_time_start_utc",
        "control_t_idx",
        "control_time_start_utc",
        "control_time_end_utc",
        "ut_hour",
        "event_doy",
        "control_doy",
        "delta_doy",
        "quiet_tier",
        "control_min_dst_window",
        "control_max_abs_dst_window",
        "event_n_active",
        "control_n_active",
        "matched",
    ]
    if events_df.empty:
        return pd.DataFrame(columns=columns)

    n_t = int(time.shape[0])
    t_start_bound = np.datetime64(start_time, "h")
    t_end_bound = np.datetime64(end_time, "h")

    if all_storm_t_indices is None:
        storm_ts = events_df["t_idx"].to_numpy(dtype=np.int64)
    else:
        storm_ts = np.asarray(all_storm_t_indices, dtype=np.int64)

    # Precompute eligible quiet candidate epochs inside test period
    ts_all = pd.to_datetime(time)
    cand_pool: dict[int, list[dict[str, object]]] = {h: [] for h in range(24)}

    in_bounds = np.flatnonzero((time >= t_start_bound) & (time <= t_end_bound))
    for ti in in_bounds:
        tc = int(ti)
        if tc < pre_buffer_hours or (tc + post_buffer_hours) >= n_t:
            continue
        if time[tc - pre_buffer_hours] < t_start_bound or time[tc + post_buffer_hours] > t_end_bound:
            continue
        if storm_ts.size > 0 and int(np.min(np.abs(storm_ts - tc))) < storm_exclusion_hours:
            continue
        seg = dst[tc - pre_buffer_hours : tc + post_buffer_hours + 1]
        if not np.all(np.isfinite(seg)):
            continue
        seg_min = float(np.min(seg))
        seg_max_abs = float(np.max(np.abs(seg)))

        if seg_min > quiet_dst_min and seg_max_abs < max_abs_dst:
            tier = 1
        elif seg_min > fallback_quiet_dst_min and seg_max_abs < (max_abs_dst + 10.0):
            tier = 2
        else:
            continue

        ts_c = ts_all[tc]
        cand_pool[int(ts_c.hour)].append(
            {
                "t_idx": tc,
                "year": int(ts_c.year),
                "doy": int(ts_c.dayofyear),
                "tier": tier,
                "min_dst": seg_min,
                "max_abs_dst": seg_max_abs,
                "n_active": n_active_by_t.get(tc, -1) if n_active_by_t is not None else -1,
            }
        )

    used_controls: list[int] = []
    out_rows: list[dict[str, object]] = []

    for _, ev in events_df.iterrows():
        ev_id = int(ev["event_id"])
        ev_t = int(ev["t_idx"])
        ev_ut = int(ev["ut_hour"])
        ev_doy = int(ev["doy"])
        ev_year = int(ev["year"])
        ev_n_act = n_active_by_t.get(ev_t, -1) if n_active_by_t is not None else -1

        best = None
        best_key = None

        for cand in cand_pool[ev_ut]:
            tc = int(cand["t_idx"])
            if any(abs(tc - u) < min_control_separation_hours for u in used_controls):
                continue
            d_doy = _circular_doy_diff(int(cand["doy"]), ev_doy)
            if d_doy > max_doy_diff:
                continue
            n_diff = (
                abs(int(cand["n_active"]) - ev_n_act)
                if (ev_n_act >= 0 and int(cand["n_active"]) >= 0)
                else 0
            )
            key = (
                int(cand["tier"]),
                d_doy,
                n_diff,
                abs(int(cand["year"]) - ev_year),
                tc,
            )
            if best_key is None or key < best_key:
                best_key = key
                best = (cand, d_doy)

        if best is None:
            out_rows.append(
                {
                    "event_id": ev_id,
                    "event_t_idx": ev_t,
                    "event_time_start_utc": ev["time_start_utc"],
                    "control_t_idx": -1,
                    "control_time_start_utc": pd.NaT,
                    "control_time_end_utc": pd.NaT,
                    "ut_hour": ev_ut,
                    "event_doy": ev_doy,
                    "control_doy": -1,
                    "delta_doy": np.nan,
                    "quiet_tier": -1,
                    "control_min_dst_window": np.nan,
                    "control_max_abs_dst_window": np.nan,
                    "event_n_active": ev_n_act,
                    "control_n_active": -1,
                    "matched": False,
                }
            )
        else:
            cand, d_doy = best
            tc = int(cand["t_idx"])
            used_controls.append(tc)
            ts_c_start = _ts_utc(time[tc])
            ts_c_end = _ts_utc(time[tc] + np.timedelta64(1, "h"))
            out_rows.append(
                {
                    "event_id": ev_id,
                    "event_t_idx": ev_t,
                    "event_time_start_utc": ev["time_start_utc"],
                    "control_t_idx": tc,
                    "control_time_start_utc": ts_c_start,
                    "control_time_end_utc": ts_c_end,
                    "ut_hour": ev_ut,
                    "event_doy": ev_doy,
                    "control_doy": int(cand["doy"]),
                    "delta_doy": int(d_doy),
                    "quiet_tier": int(cand["tier"]),
                    "control_min_dst_window": float(cand["min_dst"]),
                    "control_max_abs_dst_window": float(cand["max_abs_dst"]),
                    "event_n_active": ev_n_act,
                    "control_n_active": int(cand["n_active"]),
                    "matched": True,
                }
            )

    return pd.DataFrame(out_rows, columns=columns)


def match_at_risk_controls(
    events_df: pd.DataFrame,
    time: np.ndarray,
    dst: np.ndarray,
    bz: np.ndarray,
    all_storm_t_indices: np.ndarray | list[int] | None = None,
    threshold_nt: float = -50.0,
    start_time: str = "2023-01-01T00",
    end_time: str = "2024-12-31T23",
    pre_buffer_hours: int = 36,
    post_buffer_hours: int = 24,
    non_event_future_hours: int = 12,
    storm_exclusion_hours: int = 48,
    min_control_separation_hours: int = 24,
    dst_caliper_nt: float = 15.0,
) -> pd.DataFrame:
    """Match each storm event's pre-crossing state (lag -1) to a non-event 'at-risk' control.

    At-risk matching tests whether the network shows any incremental anomaly before Dst crosses
    `threshold_nt` compared to non-crossing periods with the SAME already-depressed Dst, 2-hour
    Dst change (Dst(-1) - Dst(-3)), and southward IMF driving Bs = max(0, -Bz) over [-3, -1].

    Alignment convention:
    - If candidate at-risk hour is `t_r` (matching event hour `t0 - 1`), we set `control_t_idx = t_r + 1`
      so that lag -1 of the control aligns with `t_r`, lag -3..-1 aligns with `[t_r - 2, t_r]`,
      and lag 0 (`control_t_idx`) is the non-crossing hour (Dst > threshold_nt over `[t_r+1, t_r+12]`).
    """
    columns = [
        "event_id",
        "event_t_idx",
        "event_time_start_utc",
        "control_t_idx",
        "control_time_start_utc",
        "control_time_end_utc",
        "event_dst_m1",
        "control_dst_m1",
        "event_ddst_2h",
        "control_ddst_2h",
        "event_bs_pre3",
        "control_bs_pre3",
        "match_distance",
        "matched",
    ]
    if events_df.empty:
        return pd.DataFrame(columns=columns)

    n_t = int(time.shape[0])
    t_start_bound = np.datetime64(start_time, "h")
    t_end_bound = np.datetime64(end_time, "h")
    bs = np.where(np.isfinite(bz), np.maximum(0.0, -bz), np.nan)

    if all_storm_t_indices is None:
        storm_ts = events_df["t_idx"].to_numpy(dtype=np.int64)
    else:
        storm_ts = np.asarray(all_storm_t_indices, dtype=np.int64)

    # Precompute non-event at-risk candidate hours t_c (where lag -1 is t_r = t_c - 1)
    cands: list[tuple[int, float, float, float]] = []
    in_bounds = np.flatnonzero((time >= t_start_bound) & (time <= t_end_bound))
    for ti in in_bounds:
        tc = int(ti)
        if tc < pre_buffer_hours or (tc + post_buffer_hours) >= n_t:
            continue
        if time[tc - pre_buffer_hours] < t_start_bound or time[tc + post_buffer_hours] > t_end_bound:
            continue
        if storm_ts.size > 0 and int(np.min(np.abs(storm_ts - tc))) < storm_exclusion_hours:
            continue
        # Must NOT have crossed <= threshold in [tc - 24, tc + non_event_future_hours]
        check_seg = dst[tc - 24 : tc + non_event_future_hours + 1]
        if not (np.all(np.isfinite(check_seg)) and np.all(check_seg > threshold_nt)):
            continue
        c_dst_m1 = float(dst[tc - 1])
        c_dst_m3 = float(dst[tc - 3])
        c_ddst_2h = c_dst_m1 - c_dst_m3
        bs_seg = bs[tc - 3 : tc]
        c_bs = float(np.nanmean(bs_seg)) if np.any(np.isfinite(bs_seg)) else np.nan
        cands.append((tc, c_dst_m1, c_ddst_2h, c_bs))

    if not cands:
        out_empty = []
        for _, ev in events_df.iterrows():
            out_empty.append(
                {
                    "event_id": int(ev["event_id"]),
                    "event_t_idx": int(ev["t_idx"]),
                    "event_time_start_utc": ev["time_start_utc"],
                    "control_t_idx": -1,
                    "control_time_start_utc": pd.NaT,
                    "control_time_end_utc": pd.NaT,
                    "event_dst_m1": float(ev["dst_m1"]),
                    "control_dst_m1": np.nan,
                    "event_ddst_2h": float(ev["ddst_m3_to_m1"]),
                    "control_ddst_2h": np.nan,
                    "event_bs_pre3": np.nan,
                    "control_bs_pre3": np.nan,
                    "match_distance": np.nan,
                    "matched": False,
                }
            )
        return pd.DataFrame(out_empty, columns=columns)

    cand_arr = np.array(cands, dtype=np.float64)
    cand_t = cand_arr[:, 0].astype(np.int64)
    cand_dst = cand_arr[:, 1]
    cand_ddst = cand_arr[:, 2]
    cand_bs = cand_arr[:, 3]

    # Scales for standardized distance (physics-informed natural scales)
    s_dst = max(float(np.nanstd(cand_dst)), 10.0)
    s_ddst = max(float(np.nanstd(cand_ddst)), 5.0)
    s_bs = max(float(np.nanstd(cand_bs)), 2.0)

    # Sort events from most extreme Dst(-1) to mildest so scarce deep-Dst controls go to extreme events first
    order = np.argsort(events_df["dst_m1"].to_numpy(dtype=np.float64))
    used_tc: list[int] = []
    matched_by_id: dict[int, dict[str, object]] = {}

    for pos in order:
        ev = events_df.iloc[int(pos)]
        ev_id = int(ev["event_id"])
        ev_t = int(ev["t_idx"])
        ev_dst_m1 = float(ev["dst_m1"])
        ev_ddst_2h = float(ev["ddst_m3_to_m1"])
        ev_bs_seg = bs[ev_t - 3 : ev_t]
        ev_bs = float(np.nanmean(ev_bs_seg)) if np.any(np.isfinite(ev_bs_seg)) else np.nan

        # Filter candidates not overlapping already-used controls and within Dst caliper
        avail = np.ones(cand_t.size, dtype=bool)
        if used_tc:
            used_arr = np.asarray(used_tc, dtype=np.int64)
            min_sep = np.min(np.abs(cand_t[:, None] - used_arr[None, :]), axis=1)
            avail &= min_sep >= min_control_separation_hours

        dst_diff = np.abs(cand_dst - ev_dst_m1)
        in_caliper = avail & (dst_diff <= dst_caliper_nt)
        if not np.any(in_caliper):
            # Relax caliper if needed so match is transparent (distance is recorded)
            in_caliper = avail

        if not np.any(in_caliper):
            matched_by_id[ev_id] = {
                "event_id": ev_id,
                "event_t_idx": ev_t,
                "event_time_start_utc": ev["time_start_utc"],
                "control_t_idx": -1,
                "control_time_start_utc": pd.NaT,
                "control_time_end_utc": pd.NaT,
                "event_dst_m1": ev_dst_m1,
                "control_dst_m1": np.nan,
                "event_ddst_2h": ev_ddst_2h,
                "control_ddst_2h": np.nan,
                "event_bs_pre3": ev_bs,
                "control_bs_pre3": np.nan,
                "match_distance": np.nan,
                "matched": False,
            }
            continue

        # Weight Dst level highest (2x), then 2h Dst change (1.5x), then southward Bs (1x)
        d2 = (2.0 * (cand_dst - ev_dst_m1) / s_dst) ** 2 + (
            1.5 * (cand_ddst - ev_ddst_2h) / s_ddst
        ) ** 2
        if np.isfinite(ev_bs):
            bs_term = np.where(np.isfinite(cand_bs), ((cand_bs - ev_bs) / s_bs) ** 2, 1.0)
            d2 = d2 + bs_term

        d_score = np.where(in_caliper, np.sqrt(d2), np.inf)
        best_i = int(np.argmin(d_score))
        best_dist = float(d_score[best_i])
        tc = int(cand_t[best_i])
        used_tc.append(tc)
        ts_c = _ts_utc(time[tc])
        ts_c_end = _ts_utc(time[tc] + np.timedelta64(1, "h"))
        matched_by_id[ev_id] = {
            "event_id": ev_id,
            "event_t_idx": ev_t,
            "event_time_start_utc": ev["time_start_utc"],
            "control_t_idx": tc,
            "control_time_start_utc": ts_c,
            "control_time_end_utc": ts_c_end,
            "event_dst_m1": ev_dst_m1,
            "control_dst_m1": float(cand_dst[best_i]),
            "event_ddst_2h": ev_ddst_2h,
            "control_ddst_2h": float(cand_ddst[best_i]),
            "event_bs_pre3": ev_bs,
            "control_bs_pre3": float(cand_bs[best_i]),
            "match_distance": best_dist,
            "matched": True,
        }

    out_rows = [matched_by_id[int(eid)] for eid in events_df["event_id"]]
    return pd.DataFrame(out_rows, columns=columns)


def match_at_risk_controls_strict(
    events_df: pd.DataFrame,
    time: np.ndarray,
    dst: np.ndarray,
    bz: np.ndarray,
    all_storm_t_indices: np.ndarray | list[int] | None = None,
    threshold_nt: float = -50.0,
    start_time: str = "2023-01-01T00",
    end_time: str = "2024-12-31T23",
    pre_buffer_hours: int = 36,
    post_buffer_hours: int = 24,
    non_event_future_hours: int = 12,
    storm_exclusion_hours: int = 48,
    min_control_separation_hours: int = 24,
    max_abs_dst_diff: float = 10.0,
    max_abs_ddst2h_diff: float = 5.0,
    max_abs_bs_diff: float = 3.0,
) -> pd.DataFrame:
    """Strict hard-caliper 1-to-1 at-risk matching requiring COMPLETE covariates and hard bounds:
      - Finite dst_m1, ddst_2h, and bs_pre3 on BOTH event and control
      - |Dst_storm(-1) - Dst_ctrl(-1)| <= max_abs_dst_diff (10 nT)
      - |dDst2h_storm - dDst2h_ctrl| <= max_abs_ddst2h_diff (5 nT)
      - |Bs_pre3_storm - Bs_pre3_ctrl| <= max_abs_bs_diff (3 nT)
    Events with no eligible control inside all three calipers are honestly marked matched=False.
    """
    columns = [
        "event_id",
        "event_t_idx",
        "event_time_start_utc",
        "control_t_idx",
        "control_time_start_utc",
        "control_time_end_utc",
        "event_dst_m1",
        "control_dst_m1",
        "event_ddst_2h",
        "control_ddst_2h",
        "event_bs_pre3",
        "control_bs_pre3",
        "abs_diff_dst_m1",
        "abs_diff_ddst_2h",
        "abs_diff_bs_pre3",
        "match_distance",
        "matched",
    ]
    if events_df.empty:
        return pd.DataFrame(columns=columns)

    n_t = int(time.shape[0])
    t_start_bound = np.datetime64(start_time, "h")
    t_end_bound = np.datetime64(end_time, "h")
    bs = np.where(np.isfinite(bz), np.maximum(0.0, -bz), np.nan)
    storm_ts = (
        events_df["t_idx"].to_numpy(dtype=np.int64)
        if all_storm_t_indices is None
        else np.asarray(all_storm_t_indices, dtype=np.int64)
    )

    cands: list[tuple[int, float, float, float]] = []
    in_bounds = np.flatnonzero((time >= t_start_bound) & (time <= t_end_bound))
    for ti in in_bounds:
        tc = int(ti)
        if tc < pre_buffer_hours or (tc + post_buffer_hours) >= n_t:
            continue
        if time[tc - pre_buffer_hours] < t_start_bound or time[tc + post_buffer_hours] > t_end_bound:
            continue
        if storm_ts.size > 0 and int(np.min(np.abs(storm_ts - tc))) < storm_exclusion_hours:
            continue
        check_seg = dst[tc - 24 : tc + non_event_future_hours + 1]
        if not (np.all(np.isfinite(check_seg)) and np.all(check_seg > threshold_nt)):
            continue
        c_dst_m1 = float(dst[tc - 1])
        c_ddst_2h = float(dst[tc - 1] - dst[tc - 3])
        bs_seg = bs[tc - 3 : tc]
        if not np.any(np.isfinite(bs_seg)):
            continue
        c_bs = float(np.nanmean(bs_seg))
        if np.isfinite(c_dst_m1) and np.isfinite(c_ddst_2h) and np.isfinite(c_bs):
            cands.append((tc, c_dst_m1, c_ddst_2h, c_bs))

    cand_arr = np.array(cands, dtype=np.float64) if cands else np.empty((0, 4), dtype=np.float64)
    cand_t = cand_arr[:, 0].astype(np.int64) if cands else np.empty(0, dtype=np.int64)
    cand_dst = cand_arr[:, 1] if cands else np.empty(0, dtype=np.float64)
    cand_ddst = cand_arr[:, 2] if cands else np.empty(0, dtype=np.float64)
    cand_bs = cand_arr[:, 3] if cands else np.empty(0, dtype=np.float64)

    order = np.argsort(events_df["dst_m1"].to_numpy(dtype=np.float64))
    used_tc: list[int] = []
    matched_by_id: dict[int, dict[str, object]] = {}

    for pos in order:
        ev = events_df.iloc[int(pos)]
        ev_id = int(ev["event_id"])
        ev_t = int(ev["t_idx"])
        ev_dst_m1 = float(ev["dst_m1"])
        ev_ddst_2h = float(ev["ddst_m3_to_m1"])
        ev_bs_seg = bs[ev_t - 3 : ev_t]
        ev_bs = float(np.nanmean(ev_bs_seg)) if np.any(np.isfinite(ev_bs_seg)) else np.nan

        unmatched_row = {
            "event_id": ev_id,
            "event_t_idx": ev_t,
            "event_time_start_utc": ev["time_start_utc"],
            "control_t_idx": -1,
            "control_time_start_utc": pd.NaT,
            "control_time_end_utc": pd.NaT,
            "event_dst_m1": ev_dst_m1,
            "control_dst_m1": np.nan,
            "event_ddst_2h": ev_ddst_2h,
            "control_ddst_2h": np.nan,
            "event_bs_pre3": ev_bs,
            "control_bs_pre3": np.nan,
            "abs_diff_dst_m1": np.nan,
            "abs_diff_ddst_2h": np.nan,
            "abs_diff_bs_pre3": np.nan,
            "match_distance": np.nan,
            "matched": False,
        }
        if not (np.isfinite(ev_dst_m1) and np.isfinite(ev_ddst_2h) and np.isfinite(ev_bs)) or cand_t.size == 0:
            matched_by_id[ev_id] = unmatched_row
            continue

        avail = np.ones(cand_t.size, dtype=bool)
        if used_tc:
            used_arr = np.asarray(used_tc, dtype=np.int64)
            avail &= np.min(np.abs(cand_t[:, None] - used_arr[None, :]), axis=1) >= min_control_separation_hours

        d_dst = np.abs(cand_dst - ev_dst_m1)
        d_ddst = np.abs(cand_ddst - ev_ddst_2h)
        d_bs = np.abs(cand_bs - ev_bs)
        eligible = (
            avail
            & (d_dst <= max_abs_dst_diff)
            & (d_ddst <= max_abs_ddst2h_diff)
            & (d_bs <= max_abs_bs_diff)
        )
        if not np.any(eligible):
            matched_by_id[ev_id] = unmatched_row
            continue

        score = np.sqrt(
            (d_dst / max_abs_dst_diff) ** 2
            + (d_ddst / max_abs_ddst2h_diff) ** 2
            + (d_bs / max_abs_bs_diff) ** 2
        )
        best_i = int(np.argmin(np.where(eligible, score, np.inf)))
        tc = int(cand_t[best_i])
        used_tc.append(tc)
        ts_c = _ts_utc(time[tc])
        ts_c_end = _ts_utc(time[tc] + np.timedelta64(1, "h"))
        matched_by_id[ev_id] = {
            "event_id": ev_id,
            "event_t_idx": ev_t,
            "event_time_start_utc": ev["time_start_utc"],
            "control_t_idx": tc,
            "control_time_start_utc": ts_c,
            "control_time_end_utc": ts_c_end,
            "event_dst_m1": ev_dst_m1,
            "control_dst_m1": float(cand_dst[best_i]),
            "event_ddst_2h": ev_ddst_2h,
            "control_ddst_2h": float(cand_ddst[best_i]),
            "event_bs_pre3": ev_bs,
            "control_bs_pre3": float(cand_bs[best_i]),
            "abs_diff_dst_m1": float(d_dst[best_i]),
            "abs_diff_ddst_2h": float(d_ddst[best_i]),
            "abs_diff_bs_pre3": float(d_bs[best_i]),
            "match_distance": float(score[best_i]),
            "matched": True,
        }

    return pd.DataFrame([matched_by_id[int(eid)] for eid in events_df["event_id"]], columns=columns)


def compute_at_risk_matching_balance(
    events_df: pd.DataFrame,
    at_risk_df: pd.DataFrame,
    time: np.ndarray,
    dst: np.ndarray,
    bz: np.ndarray,
    all_storm_t_indices: np.ndarray,
    threshold_nt: float = -50.0,
    start_time: str = "2023-01-01T00",
    end_time: str = "2024-12-31T23",
    stage_label: str = "primary_49pair",
) -> pd.DataFrame:
    """Compute pre-matching and post-matching covariate balance (means, SDs, SMD, absolute diffs, missingness)."""
    bs = np.where(np.isfinite(bz), np.maximum(0.0, -bz), np.nan)
    n_t = int(time.shape[0])
    t_s = np.datetime64(start_time, "h")
    t_e = np.datetime64(end_time, "h")

    # Pre-matching eligible non-event pool summary
    pool_dst, pool_ddst, pool_bs = [], [], []
    in_b = np.flatnonzero((time >= t_s) & (time <= t_e))
    for ti in in_b:
        tc = int(ti)
        if tc < 36 or tc + 24 >= n_t:
            continue
        if time[tc - 36] < t_s or time[tc + 24] > t_e:
            continue
        if all_storm_t_indices.size > 0 and int(np.min(np.abs(all_storm_t_indices - tc))) < 48:
            continue
        seg = dst[tc - 24 : tc + 13]
        if not (np.all(np.isfinite(seg)) and np.all(seg > threshold_nt)):
            continue
        pool_dst.append(float(dst[tc - 1]))
        pool_ddst.append(float(dst[tc - 1] - dst[tc - 3]))
        bseg = bs[tc - 3 : tc]
        pool_bs.append(float(np.nanmean(bseg)) if np.any(np.isfinite(bseg)) else np.nan)

    pool_map = {
        "dst_m1": np.asarray(pool_dst, dtype=np.float64),
        "ddst_2h": np.asarray(pool_ddst, dtype=np.float64),
        "bs_pre3": np.asarray(pool_bs, dtype=np.float64),
    }

    matched = at_risk_df[at_risk_df["matched"] == True].copy()  # noqa: E712
    ev_bs_all = np.array(
        [
            float(np.nanmean(bs[int(t) - 3 : int(t)])) if np.any(np.isfinite(bs[int(t) - 3 : int(t)])) else np.nan
            for t in events_df["t_idx"].to_numpy(dtype=np.int64)
        ],
        dtype=np.float64,
    )
    ev_all_map = {
        "dst_m1": events_df["dst_m1"].to_numpy(dtype=np.float64),
        "ddst_2h": events_df["ddst_m3_to_m1"].to_numpy(dtype=np.float64),
        "bs_pre3": ev_bs_all,
    }
    post_ev_map = {
        "dst_m1": matched["event_dst_m1"].to_numpy(dtype=np.float64),
        "ddst_2h": matched["event_ddst_2h"].to_numpy(dtype=np.float64),
        "bs_pre3": matched["event_bs_pre3"].to_numpy(dtype=np.float64),
    }
    post_ct_map = {
        "dst_m1": matched["control_dst_m1"].to_numpy(dtype=np.float64),
        "ddst_2h": matched["control_ddst_2h"].to_numpy(dtype=np.float64),
        "bs_pre3": matched["control_bs_pre3"].to_numpy(dtype=np.float64),
    }

    rows: list[dict[str, object]] = []
    for var in ("dst_m1", "ddst_2h", "bs_pre3"):
        for timing, s_arr, c_arr, paired in (
            ("before_matching_all_eligible_pool", ev_all_map[var], pool_map[var], False),
            (f"after_matching_{stage_label}", post_ev_map[var], post_ct_map[var], True),
        ):
            s_ok = s_arr[np.isfinite(s_arr)]
            c_ok = c_arr[np.isfinite(c_arr)]
            s_mean = float(np.mean(s_ok)) if s_ok.size else np.nan
            s_sd = float(np.std(s_ok, ddof=1)) if s_ok.size > 1 else np.nan
            c_mean = float(np.mean(c_ok)) if c_ok.size else np.nan
            c_sd = float(np.std(c_ok, ddof=1)) if c_ok.size > 1 else np.nan
            pooled_sd = (
                float(np.sqrt(0.5 * (s_sd ** 2 + c_sd ** 2)))
                if (np.isfinite(s_sd) and np.isfinite(c_sd))
                else np.nan
            )
            smd = (s_mean - c_mean) / pooled_sd if (np.isfinite(pooled_sd) and pooled_sd > 1e-12) else np.nan

            if paired:
                both = np.isfinite(s_arr) & np.isfinite(c_arr)
                diffs = s_arr[both] - c_arr[both]
                mean_diff = float(np.mean(diffs)) if diffs.size else np.nan
                mean_abs_diff = float(np.mean(np.abs(diffs))) if diffs.size else np.nan
                med_abs_diff = float(np.median(np.abs(diffs))) if diffs.size else np.nan
                max_abs_diff = float(np.max(np.abs(diffs))) if diffs.size else np.nan
                n_complete_pairs = int(both.sum())
            else:
                mean_diff = s_mean - c_mean
                mean_abs_diff = np.nan
                med_abs_diff = np.nan
                max_abs_diff = np.nan
                n_complete_pairs = 0

            rows.append(
                {
                    "stage": timing,
                    "variable": var,
                    "n_storm_valid": int(s_ok.size),
                    "n_storm_missing": int(s_arr.size - s_ok.size),
                    "n_ctrl_valid": int(c_ok.size),
                    "n_ctrl_missing": int(c_arr.size - c_ok.size),
                    "n_complete_pairs": n_complete_pairs,
                    "storm_mean": s_mean,
                    "storm_sd": s_sd,
                    "ctrl_mean": c_mean,
                    "ctrl_sd": c_sd,
                    "mean_diff_storm_minus_ctrl": mean_diff,
                    "smd": smd,
                    "mean_abs_pair_diff": mean_abs_diff,
                    "median_abs_pair_diff": med_abs_diff,
                    "max_abs_pair_diff": max_abs_diff,
                }
            )
    return pd.DataFrame(rows)
