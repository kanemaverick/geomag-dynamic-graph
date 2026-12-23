"""Rigorous evaluation: horizon metrics, paired block bootstrap CIs, May 2024 peak analysis,
and event-level first-crossing threshold warnings (-50 / -100 nT)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def compute_metrics(
    pred: np.ndarray,
    y_true: np.ndarray,
    pers_pred: np.ndarray,
) -> Dict[str, object]:
    """Compute per-horizon (h=1,2,3) and 3-horizon mean RMSE, MAE, r, and persistence skill scores."""
    assert pred.shape == y_true.shape == pers_pred.shape
    if not np.all(np.isfinite(pred)):
        raise ValueError("Non-finite predictions detected during evaluation.")
    if not np.all(np.isfinite(y_true)):
        raise ValueError("Non-finite ground truth detected during evaluation.")

    err = pred - y_true
    pers_err = pers_pred - y_true

    mse = np.mean(err ** 2, axis=0)
    pers_mse = np.mean(pers_err ** 2, axis=0)
    rmse = np.sqrt(mse)
    pers_rmse = np.sqrt(pers_mse)
    mae = np.mean(np.abs(err), axis=0)

    r_list = []
    for h in range(3):
        p_h, y_h = pred[:, h], y_true[:, h]
        if np.std(p_h) < 1e-8 or np.std(y_h) < 1e-8:
            r_list.append(float("nan"))
        else:
            r_list.append(float(np.corrcoef(p_h, y_h)[0, 1]))

    ss_mse = 1.0 - mse / np.maximum(pers_mse, 1e-12)
    ss_rmse = 1.0 - rmse / np.maximum(pers_rmse, 1e-12)

    return {
        "n_samples": int(len(y_true)),
        "rmse_h1": float(rmse[0]),
        "rmse_h2": float(rmse[1]),
        "rmse_h3": float(rmse[2]),
        "rmse_mean3": float(np.mean(rmse)),
        "mae_h1": float(mae[0]),
        "mae_h2": float(mae[1]),
        "mae_h3": float(mae[2]),
        "mae_mean3": float(np.mean(mae)),
        "r_h1": float(r_list[0]),
        "r_h2": float(r_list[1]),
        "r_h3": float(r_list[2]),
        "r_mean3": float(np.nanmean(r_list)),
        "skill_mse_h1": float(ss_mse[0]),
        "skill_mse_h2": float(ss_mse[1]),
        "skill_mse_h3": float(ss_mse[2]),
        "skill_mse_mean3": float(np.mean(ss_mse)),
        "skill_rmse_h1": float(ss_rmse[0]),
        "skill_rmse_h2": float(ss_rmse[1]),
        "skill_rmse_h3": float(ss_rmse[2]),
        "skill_rmse_mean3": float(np.mean(ss_rmse)),
    }


def paired_block_bootstrap(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    y_true: np.ndarray,
    block_len: int = 48,
    n_boot: int = 2000,
    seed: int = 20261223,
) -> Dict[str, Dict[str, float]]:
    """Paired moving contiguous time-block bootstrap for ΔRMSE = RMSE(A) - RMSE(B).

    Evaluates h=1, h=2, h=3 AND the 3-horizon arithmetic mean RMSE = (RMSE_1+RMSE_2+RMSE_3)/3.
    Negative delta means Model A has lower RMSE (better) than Model B.
    """
    M = len(y_true)
    if M == 0:
        raise ValueError("Empty sample array for bootstrap.")
    blen = max(1, min(int(block_len), M))
    n_blocks = int(np.ceil(M / blen))

    sq_a = ((pred_a - y_true) ** 2).astype(np.float64)  # (M, 3)
    sq_b = ((pred_b - y_true) ** 2).astype(np.float64)  # (M, 3)

    # Precompute circular block sums of squared errors for O(n_boot * n_blocks) speed & tiny RAM
    pad_a = np.concatenate([sq_a, sq_a[: blen - 1]], axis=0)
    pad_b = np.concatenate([sq_b, sq_b[: blen - 1]], axis=0)
    csum_a = np.vstack([np.zeros((1, 3)), np.cumsum(pad_a, axis=0)])
    csum_b = np.vstack([np.zeros((1, 3)), np.cumsum(pad_b, axis=0)])
    block_sum_a = csum_a[blen : blen + M] - csum_a[:M]  # (M, 3), sum over [s, s+blen)
    block_sum_b = csum_b[blen : blen + M] - csum_b[:M]

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, M, size=(n_boot, n_blocks))

    # Mean squared error over sampled contiguous blocks: (n_boot, 3)
    total_pts = float(n_blocks * blen)
    mse_a_boot = block_sum_a[starts].sum(axis=1) / total_pts
    mse_b_boot = block_sum_b[starts].sum(axis=1) / total_pts
    rmse_a_boot = np.sqrt(mse_a_boot)
    rmse_b_boot = np.sqrt(mse_b_boot)

    # Point estimates on original sample
    rmse_a_pt = np.sqrt(np.mean(sq_a, axis=0))
    rmse_b_pt = np.sqrt(np.mean(sq_b, axis=0))

    # Append 3-horizon arithmetic mean RMSE as 4th column
    rmse_a_boot4 = np.column_stack([rmse_a_boot, np.mean(rmse_a_boot, axis=1)])
    rmse_b_boot4 = np.column_stack([rmse_b_boot, np.mean(rmse_b_boot, axis=1)])
    rmse_a_pt4 = np.append(rmse_a_pt, np.mean(rmse_a_pt))
    rmse_b_pt4 = np.append(rmse_b_pt, np.mean(rmse_b_pt))

    diff_boot = rmse_a_boot4 - rmse_b_boot4
    diff_pt = rmse_a_pt4 - rmse_b_pt4

    keys = ("h1", "h2", "h3", "mean3")
    out: Dict[str, Dict[str, float]] = {}
    for i, k in enumerate(keys):
        d = diff_boot[:, i]
        lo, hi = np.percentile(d, [2.5, 97.5])
        # Two-sided bootstrap p-value for H0: delta == 0
        p_pos = float(np.mean(d >= 0.0))
        p_neg = float(np.mean(d <= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        a_lo, a_hi = np.percentile(rmse_a_boot4[:, i], [2.5, 97.5])
        b_lo, b_hi = np.percentile(rmse_b_boot4[:, i], [2.5, 97.5])
        out[k] = {
            "rmse_a": float(rmse_a_pt4[i]),
            "rmse_a_ci95_lo": float(a_lo),
            "rmse_a_ci95_hi": float(a_hi),
            "rmse_b": float(rmse_b_pt4[i]),
            "rmse_b_ci95_lo": float(b_lo),
            "rmse_b_ci95_hi": float(b_hi),
            "delta_rmse": float(diff_pt[i]),
            "delta_ci95_lo": float(lo),
            "delta_ci95_hi": float(hi),
            "p_two_sided": float(p_two),
            "block_len_h": int(blen),
            "n_boot": int(n_boot),
        }
    return out


def single_model_block_bootstrap(
    pred: np.ndarray,
    y_true: np.ndarray,
    block_len: int = 48,
    n_boot: int = 2000,
    seed: int = 20261223,
) -> Dict[str, Dict[str, float]]:
    """Contiguous time-block bootstrap 95% CI for one model's RMSE (h=1,2,3 and mean3)."""
    res = paired_block_bootstrap(pred, pred, y_true, block_len=block_len, n_boot=n_boot, seed=seed)
    return {
        k: {
            "rmse": v["rmse_a"],
            "ci95_lo": v["rmse_a_ci95_lo"],
            "ci95_hi": v["rmse_a_ci95_hi"],
        }
        for k, v in res.items()
    }


def evaluate_may2024_storm(
    times_issue: np.ndarray,
    pred: np.ndarray,
    y_true: np.ndarray,
    window_start: str = "2024-05-01T00",
    window_end: str = "2024-05-31T23",
) -> Optional[Dict[str, object]]:
    """Evaluate May 2024 superstorm minimum Dst underestimation across horizons h=1, 2, 3.

    Matches target timestamps t_target = t_issue + h inside [window_start, window_end].
    Positive underestimation means predicted minimum is less negative (weaker storm) than observed.
    """
    t0 = np.datetime64(window_start, "h")
    t1 = np.datetime64(window_end, "h")
    result: Dict[str, object] = {}
    found_any = False

    for h_idx, h in enumerate((1, 2, 3)):
        t_target = times_issue + np.timedelta64(h, "h")
        mask = (t_target >= t0) & (t_target <= t1) & np.isfinite(y_true[:, h_idx]) & np.isfinite(pred[:, h_idx])
        if not np.any(mask):
            continue
        found_any = True
        sub_t = t_target[mask]
        sub_y = y_true[mask, h_idx]
        sub_p = pred[mask, h_idx]

        i_obs_min = int(np.argmin(sub_y))
        i_pred_min = int(np.argmin(sub_p))
        obs_min = float(sub_y[i_obs_min])
        pred_min = float(sub_p[i_pred_min])
        pred_at_peak = float(sub_p[i_obs_min])
        t_obs_min = sub_t[i_obs_min]
        t_pred_min = sub_t[i_pred_min]
        lag_h = float((t_pred_min - t_obs_min) / np.timedelta64(1, "h"))

        result[f"h{h}"] = {
            "obs_min_nT": obs_min,
            "obs_min_time_utc": str(t_obs_min),
            "pred_min_nT": pred_min,
            "pred_min_time_utc": str(t_pred_min),
            "underestimation_min_nT": float(pred_min - obs_min),
            "pred_at_obs_peak_nT": pred_at_peak,
            "underestimation_at_peak_nT": float(pred_at_peak - obs_min),
            "peak_timing_lag_h": lag_h,
            "storm_window_rmse_nT": float(np.sqrt(np.mean((sub_p - sub_y) ** 2))),
        }

    return result if found_any else None


def find_first_crossing_events(
    full_time: np.ndarray,
    full_dst: np.ndarray,
    eval_issue_indices: np.ndarray,
    threshold: float,
    quiet_pre_hours: int = 24,
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
) -> Tuple[List[int], List[Dict[str, object]]]:
    """Identify ALL unmasked first-crossing event onset indices t_e on the continuous hourly timeline.

    Definition:
    - obs(t_e) <= threshold
    - ALL preceding quiet_pre_hours [t_e - 24 .. t_e - 1] have NO crossing (finite and strictly > threshold)
    - NEVER uses storm minimum; strictly first crossing onset.
    - Never silently drops events due to supervised-row filtering: returns ALL full-period events
      along with per-event availability annotations (whether pre-event issue point t_e - 1 was in
      eval_issue_indices, and explicit reason if excluded from evaluable subset).
    """
    issue_set = set(int(i) for i in eval_issue_indices)
    T = len(full_dst)
    if period_start is not None:
        t_lo = int(np.searchsorted(full_time, np.datetime64(period_start, "h"), side="left"))
    else:
        t_lo = int(eval_issue_indices.min()) + 1 if len(eval_issue_indices) > 0 else T
    if period_end is not None:
        t_hi = int(np.searchsorted(full_time, np.datetime64(period_end, "h"), side="right")) - 1
    else:
        t_hi = min(T - 1, int(eval_issue_indices.max()) + 3) if len(eval_issue_indices) > 0 else -1

    min_t = max(quiet_pre_hours, t_lo)
    max_t = min(T - 1, t_hi)
    min_issue = int(eval_issue_indices.min()) if len(eval_issue_indices) > 0 else T
    max_issue = int(eval_issue_indices.max()) if len(eval_issue_indices) > 0 else -1

    events: List[int] = []
    meta_records: List[Dict[str, object]] = []

    for t_e in range(min_t, max_t + 1):
        val = full_dst[t_e]
        if not np.isfinite(val) or val > threshold:
            continue
        prev = full_dst[t_e - quiet_pre_hours : t_e]
        if np.all(np.isfinite(prev)) and np.all(prev > threshold):
            events.append(t_e)
            has_pre1 = (t_e - 1) in issue_set
            has_pre3 = all((t_e - k) in issue_set for k in (1, 2, 3))
            if has_pre1:
                excl_reason = None
            elif (t_e - 1) < min_issue:
                excl_reason = "split_boundary_isolation_buffer"
            elif (t_e - 1) > max_issue:
                excl_reason = "end_of_series_horizon_buffer"
            else:
                excl_reason = "missing_supervised_target_row"
            meta_records.append(
                {
                    "t_e": int(t_e),
                    "event_time_utc": str(full_time[t_e]),
                    "obs_nT": float(val),
                    "has_pre1_issue": bool(has_pre1),
                    "has_pre3_issue": bool(has_pre3),
                    "exclusion_reason": excl_reason,
                }
            )
    return events, meta_records


def evaluate_event_warnings(
    full_time: np.ndarray,
    full_dst: np.ndarray,
    eval_issue_indices: np.ndarray,
    pred: np.ndarray,
    threshold: float,
    mode: str = "pre_upto_3h",
    quiet_pre_hours: int = 24,
    merge_gap_hours: int = 24,
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
) -> Dict[str, object]:
    """Event-level first-crossing advance warning evaluation (strictly BEFORE target crossing).

    Counts ALL unmasked first-crossing events in [period_start, period_end] so NO miss can ever
    vanish due to supervised-row filtering; also reports evaluable-subset counts and exact exclusion
    reasons if any event fell in a boundary buffer.
    """
    events, ev_meta = find_first_crossing_events(
        full_time,
        full_dst,
        eval_issue_indices,
        threshold=threshold,
        quiet_pre_hours=quiet_pre_hours,
        period_start=period_start,
        period_end=period_end,
    )

    # 1. Identify raw pre-crossing alert trigger issue times (strictly obs(t) > threshold)
    triggers: List[int] = []
    for k, t in enumerate(eval_issue_indices):
        t_int = int(t)
        obs_t = full_dst[t_int]
        if not np.isfinite(obs_t) or obs_t <= threshold:
            continue
        p = pred[k]
        if mode == "pre_1h":
            fired = bool(p[0] <= threshold)
        elif mode == "pre_3h_exact":
            fired = bool(p[2] <= threshold)
        elif mode == "pre_upto_3h":
            fired = bool(np.min(p) <= threshold)
        else:
            raise ValueError(f"Unknown warning mode: {mode}")
        if fired:
            triggers.append(t_int)

    # 2. Merge duplicate alarms into deduplicated alert episodes
    episodes: List[List[int]] = []
    for t_a in triggers:
        if not episodes or (t_a - episodes[-1][-1] > merge_gap_hours):
            episodes.append([t_a])
        else:
            episodes[-1].append(t_a)

    # 3. Match ALL full-period observed events to pre-event trigger windows (strictly BEFORE t_e, max 3h ahead)
    max_lead = 1 if mode == "pre_1h" else 3
    matched_episode_ids = set()
    hits = 0
    misses = 0
    evaluable_events = 0
    excluded_events = []
    lead_times: List[int] = []
    event_records = []

    for t_e, meta in zip(events, ev_meta):
        if meta["has_pre1_issue"]:
            evaluable_events += 1
        else:
            excluded_events.append(meta)

        win_lo = t_e - max_lead
        win_hi = t_e - 1
        best_lead = None
        hit_ep_ids = []
        for ep_id, ep_triggers in enumerate(episodes):
            in_win = [ta for ta in ep_triggers if win_lo <= ta <= win_hi]
            if in_win:
                hit_ep_ids.append(ep_id)
                earliest = min(in_win)
                lead = t_e - earliest
                if best_lead is None or lead > best_lead:
                    best_lead = lead
        if best_lead is not None:
            hits += 1
            lead_times.append(int(best_lead))
            for ep_id in hit_ep_ids:
                matched_episode_ids.add(ep_id)
            event_records.append(
                {
                    **meta,
                    "hit": True,
                    "lead_h": int(best_lead),
                }
            )
        else:
            misses += 1
            event_records.append(
                {
                    **meta,
                    "hit": False,
                    "lead_h": None,
                }
            )

    false_alarms = len(episodes) - len(matched_episode_ids)
    n_events_full = len(events)
    n_merged_alerts = len(episodes)

    # Conservative full-period denominators (never drops unpredicted events!)
    pod = float(hits / n_events_full) if n_events_full > 0 else float("nan")
    miss_rate = float(misses / n_events_full) if n_events_full > 0 else float("nan")
    pod_evaluable = float(hits / evaluable_events) if evaluable_events > 0 else float("nan")
    far = float(false_alarms / n_merged_alerts) if n_merged_alerts > 0 else 0.0
    csi_denom = hits + misses + false_alarms
    csi = float(hits / csi_denom) if csi_denom > 0 else float("nan")

    lead_counts = {1: 0, 2: 0, 3: 0}
    for lt in lead_times:
        if lt in lead_counts:
            lead_counts[lt] += 1

    excl_summary: Dict[str, int] = {}
    for ex in excluded_events:
        r = str(ex["exclusion_reason"])
        excl_summary[r] = excl_summary.get(r, 0) + 1

    return {
        "threshold_nT": float(threshold),
        "mode": mode,
        "quiet_pre_hours": int(quiet_pre_hours),
        "merge_gap_hours": int(merge_gap_hours),
        "n_events": int(n_events_full),
        "n_events_evaluable": int(evaluable_events),
        "n_events_excluded_buffer": int(n_events_full - evaluable_events),
        "exclusion_reasons": excl_summary,
        "hits": int(hits),
        "misses": int(misses),
        "n_raw_alert_hours": int(len(triggers)),
        "n_merged_alerts": int(n_merged_alerts),
        "matched_alert_episodes": int(len(matched_episode_ids)),
        "false_alarms": int(false_alarms),
        "pod": pod,
        "pod_evaluable": pod_evaluable,
        "miss_rate": miss_rate,
        "far": far,
        "csi": csi,
        "lead_mean_h": float(np.mean(lead_times)) if lead_times else float("nan"),
        "lead_median_h": float(np.median(lead_times)) if lead_times else float("nan"),
        "lead_min_h": int(min(lead_times)) if lead_times else None,
        "lead_max_h": int(max(lead_times)) if lead_times else None,
        "lead_counts_1h": int(lead_counts[1]),
        "lead_counts_2h": int(lead_counts[2]),
        "lead_counts_3h": int(lead_counts[3]),
        "events": event_records,
    }


def make_ex_window_mask(
    times_issue: np.ndarray,
    exclude_start: str = "2024-05-09T00",
    exclude_end: str = "2024-05-14T23",
    horizons: Sequence[int] = (1, 2, 3),
) -> np.ndarray:
    """Boolean keep-mask excluding all test samples whose issue OR target time falls in [exclude_start, exclude_end] UTC."""
    t0 = np.datetime64(exclude_start, "h")
    t1 = np.datetime64(exclude_end, "h")
    in_excl = (times_issue >= t0) & (times_issue <= t1)
    for h in horizons:
        th = times_issue + np.timedelta64(int(h), "h")
        in_excl = in_excl | ((th >= t0) & (th <= t1))
    return ~in_excl
