"""Self-implemented metrics, operational alerting (3h cooldown, 1-to-1 matching), and calendar-block bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def average_precision_step(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact non-trapezoidal step-function Average Precision (AP), tie-aware.

    Computes AP = sum_k (R_k - R_{k-1}) * P_k over distinct score thresholds in descending order.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("y_true and y_score must be 1D arrays of identical length")
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Collapse ties at the last index of each distinct score value
    distinct = np.flatnonzero(np.diff(s_sorted) != 0.0)
    thresh_idx = np.concatenate([distinct, np.array([y_sorted.size - 1], dtype=np.int64)])

    tps = np.cumsum(y_sorted, dtype=np.float64)[thresh_idx]
    totals = (thresh_idx + 1).astype(np.float64)
    precision = tps / totals
    recall = tps / float(n_pos)

    recall_prev = np.concatenate([np.array([0.0], dtype=np.float64), recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def precision_recall_step_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (precision, recall, thresholds) arrays for plotting step PR curves."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    distinct = np.flatnonzero(np.diff(s_sorted) != 0.0)
    thresh_idx = np.concatenate([distinct, np.array([y_sorted.size - 1], dtype=np.int64)])
    tps = np.cumsum(y_sorted, dtype=np.float64)[thresh_idx]
    totals = (thresh_idx + 1).astype(np.float64)
    precision = tps / totals
    recall = tps / float(n_pos) if n_pos > 0 else np.zeros_like(tps)
    thresholds = s_sorted[thresh_idx]
    # Prepend anchor (recall=0, precision=1)
    precision_out = np.concatenate([np.array([1.0]), precision])
    recall_out = np.concatenate([np.array([0.0]), recall])
    return precision_out, recall_out, thresholds


def brier_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact Brier score: mean((p - y)^2)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def brier_skill_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier Skill Score relative to climatological base-rate forecast p_bar."""
    y = np.asarray(y_true, dtype=np.float64)
    p_bar = float(np.mean(y))
    bs_ref = p_bar * (1.0 - p_bar)
    if bs_ref <= 0.0:
        return float("nan")
    return float(1.0 - brier_score_np(y, y_prob) / bs_ref)


def log_loss_np(y_true: np.ndarray, y_prob: np.ndarray, eps: float | None = None) -> float:
    """Exact clipped binary cross-entropy (log loss), matching scikit-learn machine-eps clipping."""
    y = np.asarray(y_true, dtype=np.float64)
    if eps is None:
        eps = float(np.finfo(np.float64).eps)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware ROC-AUC via Mann-Whitney U / average rank statistic."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Assign 1-based average ranks across tied values
    n = s_sorted.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    rank_sum_pos = float(np.sum(ranks[y_sorted == 1]))
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


def roc_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (fpr, tpr) for plotting ROC curves."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.flatnonzero(np.diff(s_sorted) != 0.0)
    thresh_idx = np.concatenate([distinct, np.array([y_sorted.size - 1], dtype=np.int64)])
    tps = np.cumsum(y_sorted, dtype=np.float64)[thresh_idx]
    fps = (thresh_idx + 1).astype(np.float64) - tps
    tpr = np.concatenate([np.array([0.0]), tps / float(n_pos)])
    fpr = np.concatenate([np.array([0.0]), fps / float(n_neg)])
    return fpr, tpr


def compute_scalar_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute full suite of probabilistic discrimination and calibration metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    base_rate = float(np.mean(y))
    return {
        "n_eligible": int(y.size),
        "n_positive": int(y.sum()),
        "base_rate": base_rate,
        "ap": average_precision_step(y, p),
        "brier": brier_score_np(y, p),
        "bss": brier_skill_score_np(y, p),
        "roc_auc": roc_auc_np(y, p),
        "log_loss": log_loss_np(y, p),
        "mean_pred_prob": float(np.mean(p)),
        "calib_ratio_pred_over_obs": float(np.mean(p) / base_rate) if base_rate > 0 else float("nan"),
    }


def calibration_bins_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    model_id: str,
    split: str,
    edges: tuple[float, ...] = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.000001),
) -> pd.DataFrame:
    """Compute fixed-edge probability calibration reliability table."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        m = (p >= lo) & (p < hi)
        cnt = int(m.sum())
        rows.append(
            {
                "split": split,
                "model_id": model_id,
                "bin_idx": k,
                "prob_lo": float(lo),
                "prob_hi": float(min(hi, 1.0)),
                "n_hours": cnt,
                "n_pos": int(y[m].sum()) if cnt > 0 else 0,
                "mean_pred_prob": float(np.mean(p[m])) if cnt > 0 else float("nan"),
                "obs_freq": float(np.mean(y[m])) if cnt > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def compute_frozen_threshold(val_eligible_probs: np.ndarray, q: float = 0.99) -> float:
    """Freeze model alert threshold strictly as the q-th quantile of 2022 eligible scores (unlabeled)."""
    p = np.asarray(val_eligible_probs, dtype=np.float64)
    if p.size == 0 or not np.all(np.isfinite(p)):
        raise ValueError("Validation eligible probabilities must be non-empty and finite")
    return float(np.quantile(p, q))


def evaluate_alerts_1to1(
    split_df: pd.DataFrame,
    events_in_split: pd.DataFrame,
    *,
    prob_col: str,
    model_id: str,
    split_name: str,
    threshold: float,
    cooldown_hours: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run chronological operational alerting with 3-hour cooldown and exact 1-to-1 event matching.

    Protocol:
      - Iterate chronologically through evaluable issue hours t in split_df (sorted by t_idx).
      - An alert is issued at hour t (published at time_end_utc = time[t] + 1h, valid for
        target hours [t+1, t+2, t+3]) iff:
          (1) t is eligible (past 24h Dst[t-23..t] > -50 nT and inside split eval window),
          (2) score(t) >= threshold, and
          (3) t >= next_allowed_t (not in cooldown from an active alert).
      - When an alert fires at t_a, next_allowed_t = t_a + cooldown_hours (default 3h). Thus
        t_a+1 and t_a+2 are suppressed during the active 3h validity window [t_a+1, t_a+3],
        and the next alert may fire at t_a+3 covering the disjoint window [t_a+4, t_a+6].
      - Because alert validity windows [t_a+1, t_a+3] are pairwise disjoint AND distinct
        24h-quiet crossing events are separated by >= 25h, matching between alerts and
        evaluable crossing events is strictly 1-to-1:
          * Hit: alert [t_a+1, t_a+3] contains a unique evaluable crossing event e.
          * False Alarm: alert [t_a+1, t_a+3] contains no crossing event.
          * Miss: evaluable crossing event e is not contained in any alert's [t_a+1, t_a+3].
      - Lead times for every Hit:
          * lead_to_event_start_h = time[e] - (time[t_a] + 1h) = e - t_a - 1 in {0, 1, 2} h.
          * lead_to_event_end_h   = (time[e] + 1h) - (time[t_a] + 1h) = e - t_a in {1, 2, 3} h.
    """
    sdf = split_df.sort_values("t_idx").reset_index(drop=True)
    ev_eval = events_in_split[events_in_split["is_evaluable_in_split"]].sort_values("cross_idx").copy()
    ev_by_cross: dict[int, dict[str, Any]] = {
        int(row["cross_idx"]): row.to_dict() for _, row in ev_eval.iterrows()
    }

    t_arr = sdf["t_idx"].to_numpy(dtype=np.int64)
    el_arr = sdf["is_eligible_eval"].to_numpy(dtype=bool)
    p_arr = sdf[prob_col].to_numpy(dtype=np.float64)
    t_start_arr = sdf["time_start_utc"].to_numpy()
    t_end_arr = sdf["time_end_utc"].to_numpy()
    dst_arr = sdf["dst_t"].to_numpy(dtype=np.float64)

    next_allowed_t = -10**9
    suppressed_triggers = 0
    raw_exceedances = 0
    matched_event_cross_idxs: dict[int, dict[str, Any]] = {}
    alert_rows: list[dict[str, Any]] = []

    for i in range(len(sdf)):
        if not el_arr[i]:
            continue
        score = float(p_arr[i])
        if not np.isfinite(score) or score < threshold:
            continue
        raw_exceedances += 1
        t_a = int(t_arr[i])
        if t_a < next_allowed_t:
            suppressed_triggers += 1
            continue

        # Fire alert at issue hour t_a (valid for [t_a+1, t_a+3])
        next_allowed_t = t_a + cooldown_hours
        hits_in_window = [e for e in (t_a + 1, t_a + 2, t_a + 3) if e in ev_by_cross]
        if len(hits_in_window) > 1:
            raise RuntimeError(f"Multiple 24h-quiet events inside 3h alert window at t={t_a}: {hits_in_window}")

        if len(hits_in_window) == 1:
            e = hits_in_window[0]
            if e in matched_event_cross_idxs:
                raise RuntimeError(f"Event {e} matched more than once — violates 1-to-1 invariant!")
            ev_rec = ev_by_cross[e]
            lead_start = int(e - t_a - 1)  # 0, 1, or 2
            lead_end = int(e - t_a)  # 1, 2, or 3
            outcome = "hit"
            alert_rec = {
                "split": split_name,
                "model_id": model_id,
                "alert_idx": len(alert_rows) + 1,
                "issue_t_idx": t_a,
                "issue_hour_start_utc": str(t_start_arr[i]),
                "alert_release_utc": str(t_end_arr[i]),
                "score": score,
                "threshold": float(threshold),
                "dst_at_issue_nt": float(dst_arr[i]),
                "valid_target_t_start": t_a + 1,
                "valid_target_t_end": t_a + 3,
                "outcome": outcome,
                "matched_event_id": int(ev_rec["event_id"]),
                "matched_cross_idx": int(e),
                "matched_cross_start_utc": str(ev_rec["cross_time_start_utc"]),
                "matched_cross_end_utc": str(ev_rec["cross_time_end_utc"]),
                "lead_to_event_start_h": lead_start,
                "lead_to_event_end_h": lead_end,
            }
            matched_event_cross_idxs[e] = alert_rec
        else:
            alert_rec = {
                "split": split_name,
                "model_id": model_id,
                "alert_idx": len(alert_rows) + 1,
                "issue_t_idx": t_a,
                "issue_hour_start_utc": str(t_start_arr[i]),
                "alert_release_utc": str(t_end_arr[i]),
                "score": score,
                "threshold": float(threshold),
                "dst_at_issue_nt": float(dst_arr[i]),
                "valid_target_t_start": t_a + 1,
                "valid_target_t_end": t_a + 3,
                "outcome": "false_alarm",
                "matched_event_id": -1,
                "matched_cross_idx": -1,
                "matched_cross_start_utc": "",
                "matched_cross_end_utc": "",
                "lead_to_event_start_h": np.nan,
                "lead_to_event_end_h": np.nan,
            }
        alert_rows.append(alert_rec)

    alerts_df = pd.DataFrame(alert_rows)

    # Event-level outcome table (one row per evaluable event)
    event_out_rows: list[dict[str, Any]] = []
    for _, ev in ev_eval.iterrows():
        e = int(ev["cross_idx"])
        hit_rec = matched_event_cross_idxs.get(e)
        event_out_rows.append(
            {
                "split": split_name,
                "model_id": model_id,
                "event_id": int(ev["event_id"]),
                "cross_idx": e,
                "cross_time_start_utc": str(ev["cross_time_start_utc"]),
                "cross_time_end_utc": str(ev["cross_time_end_utc"]),
                "dst_at_cross_nt": float(ev["dst_at_cross_nt"]),
                "dst_m1_nt": float(ev["dst_m1_nt"]),
                "n_positive_windows_in_split": int(ev["n_positive_windows_in_split"]),
                "detected": bool(hit_rec is not None),
                "outcome": "hit" if hit_rec is not None else "miss",
                "alert_issue_t_idx": int(hit_rec["issue_t_idx"]) if hit_rec is not None else -1,
                "alert_release_utc": str(hit_rec["alert_release_utc"]) if hit_rec is not None else "",
                "alert_score": float(hit_rec["score"]) if hit_rec is not None else np.nan,
                "lead_to_event_start_h": float(hit_rec["lead_to_event_start_h"]) if hit_rec is not None else np.nan,
                "lead_to_event_end_h": float(hit_rec["lead_to_event_end_h"]) if hit_rec is not None else np.nan,
            }
        )
    events_out_df = pd.DataFrame(event_out_rows)

    n_events = int(len(ev_eval))
    n_alerts = int(len(alert_rows))
    n_hits = int(len(matched_event_cross_idxs))
    n_false_alarms = int(n_alerts - n_hits)
    n_misses = int(n_events - n_hits)

    lead_starts = np.array([r["lead_to_event_start_h"] for r in matched_event_cross_idxs.values()], dtype=np.float64)
    lead_ends = np.array([r["lead_to_event_end_h"] for r in matched_event_cross_idxs.values()], dtype=np.float64)

    summary = {
        "split": split_name,
        "model_id": model_id,
        "threshold_p99_val2022": float(threshold),
        "cooldown_hours": int(cooldown_hours),
        "n_eligible_hours": int(el_arr.sum()),
        "raw_threshold_exceedance_hours": int(raw_exceedances),
        "raw_exceedance_rate": float(raw_exceedances / int(el_arr.sum())) if int(el_arr.sum()) > 0 else np.nan,
        "cooldown_suppressed_hours": int(suppressed_triggers),
        "n_evaluable_events": n_events,
        "n_alerts_issued": n_alerts,
        "n_hits": n_hits,
        "n_misses": n_misses,
        "n_false_alarms": n_false_alarms,
        "pod_event_recall": float(n_hits / n_events) if n_events > 0 else np.nan,
        "far_false_alarm_ratio": float(n_false_alarms / n_alerts) if n_alerts > 0 else np.nan,
        "event_precision": float(n_hits / n_alerts) if n_alerts > 0 else np.nan,
        "csi": float(n_hits / (n_hits + n_misses + n_false_alarms)) if (n_hits + n_misses + n_false_alarms) > 0 else np.nan,
        "lead_to_start_mean_h": float(np.mean(lead_starts)) if lead_starts.size > 0 else np.nan,
        "lead_to_start_median_h": float(np.median(lead_starts)) if lead_starts.size > 0 else np.nan,
        "lead_to_start_0h_count": int(np.sum(lead_starts == 0)) if lead_starts.size > 0 else 0,
        "lead_to_start_1h_count": int(np.sum(lead_starts == 1)) if lead_starts.size > 0 else 0,
        "lead_to_start_2h_count": int(np.sum(lead_starts == 2)) if lead_starts.size > 0 else 0,
        "lead_to_end_mean_h": float(np.mean(lead_ends)) if lead_ends.size > 0 else np.nan,
        "lead_to_end_median_h": float(np.median(lead_ends)) if lead_ends.size > 0 else np.nan,
        "lead_to_end_1h_count": int(np.sum(lead_ends == 1)) if lead_ends.size > 0 else 0,
        "lead_to_end_2h_count": int(np.sum(lead_ends == 2)) if lead_ends.size > 0 else 0,
        "lead_to_end_3h_count": int(np.sum(lead_ends == 3)) if lead_ends.size > 0 else 0,
    }
    return alerts_df, events_out_df, summary


def calendar_block_paired_bootstrap(
    split_calendar_df: pd.DataFrame,
    prob_cols: dict[str, str],
    *,
    contrasts: tuple[tuple[str, str], ...] = (("C", "B"), ("B", "A"), ("C", "A")),
    block_days: int = 7,
    n_boot: int = 2000,
    seed: int = 20261223,
    family_label: str = "logreg",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Paired calendar-time contiguous block bootstrap preserving missing/ineligible calendar timeline.

    CRITICAL DESIGN:
      - `split_calendar_df` MUST be the FULL continuous hourly calendar grid of the split
        (e.g., all 17,544 consecutive UTC hours of 2023-2024), NOT pre-filtered eligible rows!
      - Contiguous calendar blocks of `block_days * 24` hours are formed on the unbroken
        calendar timeline (retaining all boundary-embargoed and ineligible hours inside their
        true calendar blocks).
      - In each bootstrap replicate b = 1..n_boot, we resample K calendar blocks with
        replacement (same blocks for all models A, B, C -> strictly paired), apply the
        `is_eligible_eval` mask inside the resampled blocks, and compute AP, Brier, ROC-AUC,
        LogLoss, and paired contrasts (C-B, B-A, C-A).
    """
    sdf = split_calendar_df.sort_values("t_idx").reset_index(drop=True)
    t_idx = sdf["t_idx"].to_numpy(dtype=np.int64)
    if not bool(np.all(np.diff(t_idx) == 1)):
        raise ValueError("split_calendar_df MUST be a strictly continuous 1-hour calendar grid!")

    n_cal_hours = len(sdf)
    block_len = int(block_days * 24)
    el_mask = sdf["is_eligible_eval"].to_numpy(dtype=bool)
    y_all = sdf["y_3h_cross50"].to_numpy(dtype=np.int64)
    model_names = list(prob_cols.keys())
    probs_all = {m: sdf[col].to_numpy(dtype=np.float64) for m, col in prob_cols.items()}

    # Partition full continuous calendar timeline into contiguous calendar blocks
    block_el_y: list[np.ndarray] = []
    block_el_p: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    block_lengths: list[int] = []
    block_n_el: list[int] = []
    block_n_pos: list[int] = []

    for start in range(0, n_cal_hours, block_len):
        end = min(start + block_len, n_cal_hours)
        block_lengths.append(end - start)
        sub_mask = el_mask[start:end]
        y_b = y_all[start:end][sub_mask]
        block_el_y.append(y_b)
        block_n_el.append(int(y_b.size))
        block_n_pos.append(int(y_b.sum()))
        for m in model_names:
            block_el_p[m].append(probs_all[m][start:end][sub_mask])

    n_blocks = len(block_lengths)
    n_pos_blocks = int(sum(1 for x in block_n_pos if x > 0))
    n_zero_el_blocks = int(sum(1 for x in block_n_el if x == 0))

    # Point estimates on original unresampled data
    y_orig = y_all[el_mask]
    point_models: dict[str, dict[str, float]] = {}
    for m in model_names:
        point_models[m] = compute_scalar_metrics(y_orig, probs_all[m][el_mask])

    metric_keys = ("ap", "brier", "roc_auc", "log_loss")
    boot_model_vals: dict[str, dict[str, np.ndarray]] = {
        m: {k: np.full(n_boot, np.nan, dtype=np.float64) for k in metric_keys}
        for m in model_names
    }
    boot_contrast_vals: dict[str, dict[str, np.ndarray]] = {
        f"{hi}-{lo}": {k: np.full(n_boot, np.nan, dtype=np.float64) for k in metric_keys}
        for hi, lo in contrasts
    }
    boot_n_el = np.zeros(n_boot, dtype=np.int64)
    boot_n_pos = np.zeros(n_boot, dtype=np.int64)

    rng = np.random.default_rng(seed)
    sampled_blocks = rng.integers(0, n_blocks, size=(n_boot, n_blocks))

    for b in range(n_boot):
        idxs = sampled_blocks[b]
        y_parts = [block_el_y[i] for i in idxs if block_el_y[i].size > 0]
        if not y_parts:
            continue
        y_b = np.concatenate(y_parts)
        boot_n_el[b] = y_b.size
        n_p = int(y_b.sum())
        boot_n_pos[b] = n_p
        if n_p == 0 or n_p == y_b.size:
            continue

        cur_metrics: dict[str, dict[str, float]] = {}
        for m in model_names:
            p_b = np.concatenate([block_el_p[m][i] for i in idxs if block_el_y[i].size > 0])
            res_m = {
                "ap": average_precision_step(y_b, p_b),
                "brier": brier_score_np(y_b, p_b),
                "roc_auc": roc_auc_np(y_b, p_b),
                "log_loss": log_loss_np(y_b, p_b),
            }
            cur_metrics[m] = res_m
            for k in metric_keys:
                boot_model_vals[m][k][b] = res_m[k]

        for hi, lo in contrasts:
            cname = f"{hi}-{lo}"
            for k in metric_keys:
                boot_contrast_vals[cname][k][b] = cur_metrics[hi][k] - cur_metrics[lo][k]

    def _summarize(point: float, arr: np.ndarray) -> dict[str, Any]:
        fin = arr[np.isfinite(arr)]
        n_valid = int(fin.size)
        if n_valid == 0:
            return {
                "point_estimate": float(point),
                "boot_mean": np.nan,
                "boot_sd": np.nan,
                "ci95_lo": np.nan,
                "ci95_hi": np.nan,
                "p_two_sided_vs_0": np.nan,
                "frac_gt_0": np.nan,
                "n_valid_replicates": 0,
            }
        lo95, hi95 = np.quantile(fin, [0.025, 0.975])
        frac_gt = float(np.mean(fin > 0.0))
        frac_lt = float(np.mean(fin < 0.0))
        p_two = float(min(1.0, 2.0 * min(np.mean(fin <= 0.0), np.mean(fin >= 0.0))))
        return {
            "point_estimate": float(point),
            "boot_mean": float(np.mean(fin)),
            "boot_sd": float(np.std(fin, ddof=1)),
            "ci95_lo": float(lo95),
            "ci95_hi": float(hi95),
            "p_two_sided_vs_0": p_two,
            "frac_gt_0": frac_gt,
            "frac_lt_0": frac_lt,
            "n_valid_replicates": n_valid,
        }

    model_rows: list[dict[str, Any]] = []
    for m in model_names:
        for k in metric_keys:
            row = {
                "family": family_label,
                "model": m,
                "metric": k,
                "block_days": int(block_days),
                "n_blocks": n_blocks,
                "n_pos_blocks": n_pos_blocks,
                "n_boot": int(n_boot),
                **_summarize(point_models[m][k], boot_model_vals[m][k]),
            }
            model_rows.append(row)

    contrast_rows: list[dict[str, Any]] = []
    for hi, lo in contrasts:
        cname = f"{hi}-{lo}"
        for k in metric_keys:
            pt = point_models[hi][k] - point_models[lo][k]
            row = {
                "family": family_label,
                "contrast": cname,
                "metric": k,
                "block_days": int(block_days),
                "n_blocks": n_blocks,
                "n_pos_blocks": n_pos_blocks,
                "n_boot": int(n_boot),
                **_summarize(pt, boot_contrast_vals[cname][k]),
            }
            contrast_rows.append(row)

    boot_meta = {
        "family": family_label,
        "block_days": int(block_days),
        "block_hours": int(block_len),
        "n_calendar_hours": int(n_cal_hours),
        "n_blocks": int(n_blocks),
        "last_block_hours": int(block_lengths[-1]),
        "n_blocks_with_ge1_positive": int(n_pos_blocks),
        "n_blocks_with_0_eligible": int(n_zero_el_blocks),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "boot_eligible_hours_mean": float(np.mean(boot_n_el)),
        "boot_positives_mean": float(np.mean(boot_n_pos)),
        "boot_positives_sd": float(np.std(boot_n_pos, ddof=1)),
        "boot_positives_min": int(np.min(boot_n_pos)),
        "boot_positives_max": int(np.max(boot_n_pos)),
    }
    return pd.DataFrame(model_rows), pd.DataFrame(contrast_rows), boot_meta
