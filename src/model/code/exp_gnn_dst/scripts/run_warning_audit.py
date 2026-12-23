#!/usr/bin/env python3
"""Offline 1-to-1 auditable warning verification and At-Risk 3h-cooldown sensitivity analysis.

Reads ONLY the frozen test predictions (predictions_test.csv.gz) and hourly_qc.npz — ZERO retraining.
Outputs:
  1. warning_audit_frozen_24h_summary.csv & warning_audit_frozen_24h_ledger.csv
     (strict 1-to-1 chronological matching of 24h-merged alerts, proving no alert matches twice)
  2. warning_at_risk_3h_cooldown_summary.csv & warning_at_risk_3h_cooldown_ledger.csv
     (at-risk filter: obs > thr over all 24h ending at t [t-23..t]; trigger min(h1,h2,h3) <= thr;
      fixed 3h cooldown merge so next alert >= t+3; strict 1-to-1 matching to first crossings in [t+1..t+3];
      computed on 3-seed ensemble mean predictions plus per-seed rows).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.dataset import load_hourly_npz
from src.evaluate import find_first_crossing_events


def strict_1to1_frozen_24h_audit(
    full_time: np.ndarray,
    full_dst: np.ndarray,
    issue_indices: np.ndarray,
    pred: np.ndarray,
    threshold: float,
    mode: str = "pre_upto_3h",
    quiet_pre_hours: int = 24,
    merge_gap_hours: int = 24,
    period_start: str = "2023-01-01T00",
    period_end: str = "2024-12-31T23",
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Strict 1-to-1 chronological matching for 24h-merged alerts so no alert can ever match twice."""
    events, ev_meta = find_first_crossing_events(
        full_time, full_dst, issue_indices, threshold=threshold,
        quiet_pre_hours=quiet_pre_hours, period_start=period_start, period_end=period_end,
    )
    max_lead = 1 if mode == "pre_1h" else 3

    triggers: List[int] = []
    for k, t in enumerate(issue_indices):
        ti = int(t)
        if not np.isfinite(full_dst[ti]) or full_dst[ti] <= threshold:
            continue
        p = pred[k]
        fired = bool(p[0] <= threshold) if mode == "pre_1h" else (
            bool(p[2] <= threshold) if mode == "pre_3h_exact" else bool(np.min(p) <= threshold)
        )
        if fired:
            triggers.append(ti)

    # Merge triggers separated by <= merge_gap_hours into deduplicated alert episodes
    episodes: List[List[int]] = []
    for ta in triggers:
        if not episodes or (ta - episodes[-1][-1] > merge_gap_hours):
            episodes.append([ta])
        else:
            episodes[-1].append(ta)

    # Strict chronological 1-to-1 matching: each episode can match at most ONE event, each event at most ONE episode
    used_events = set()
    used_episodes = set()
    ledger: List[Dict[str, object]] = []
    lead_times: List[int] = []

    for ep_id, ep in enumerate(episodes):
        matched_ev_idx = None
        matched_lead = None
        matched_trigger = None
        for ev_idx, t_e in enumerate(events):
            if ev_idx in used_events:
                continue
            in_win = [ta for ta in ep if (t_e - max_lead) <= ta <= (t_e - 1)]
            if in_win:
                matched_ev_idx = ev_idx
                matched_trigger = min(in_win)
                matched_lead = t_e - matched_trigger
                break
        if matched_ev_idx is not None:
            used_events.add(matched_ev_idx)
            used_episodes.add(ep_id)
            lead_times.append(int(matched_lead))
            t_e = events[matched_ev_idx]
            ledger.append(
                {
                    "record_type": "ALERT_HIT",
                    "alert_id": ep_id + 1,
                    "alert_start_utc": str(full_time[ep[0]]),
                    "alert_end_utc": str(full_time[ep[-1]]),
                    "alert_n_hours": len(ep),
                    "trigger_match_utc": str(full_time[matched_trigger]),
                    "event_id": matched_ev_idx + 1,
                    "event_time_utc": str(full_time[t_e]),
                    "event_obs_nT": float(full_dst[t_e]),
                    "lead_h": int(matched_lead),
                }
            )
        else:
            ledger.append(
                {
                    "record_type": "ALERT_FALSE_ALARM",
                    "alert_id": ep_id + 1,
                    "alert_start_utc": str(full_time[ep[0]]),
                    "alert_end_utc": str(full_time[ep[-1]]),
                    "alert_n_hours": len(ep),
                    "trigger_match_utc": "",
                    "event_id": None,
                    "event_time_utc": "",
                    "event_obs_nT": np.nan,
                    "lead_h": np.nan,
                }
            )

    for ev_idx, t_e in enumerate(events):
        if ev_idx not in used_events:
            ledger.append(
                {
                    "record_type": "EVENT_MISS",
                    "alert_id": None,
                    "alert_start_utc": "",
                    "alert_end_utc": "",
                    "alert_n_hours": 0,
                    "trigger_match_utc": "",
                    "event_id": ev_idx + 1,
                    "event_time_utc": str(full_time[t_e]),
                    "event_obs_nT": float(full_dst[t_e]),
                    "lead_h": np.nan,
                }
            )

    hits = len(used_events)
    n_events = len(events)
    misses = n_events - hits
    n_alerts = len(episodes)
    fa = n_alerts - hits
    pod = hits / n_events if n_events > 0 else float("nan")
    far = fa / n_alerts if n_alerts > 0 else 0.0
    csi = hits / (hits + misses + fa) if (hits + misses + fa) > 0 else float("nan")

    summary = {
        "protocol": "frozen_24h_merge_strict_1to1",
        "threshold_nT": float(threshold),
        "mode": mode,
        "n_events": int(n_events),
        "hits": int(hits),
        "misses": int(misses),
        "n_merged_alerts": int(n_alerts),
        "false_alarms": int(fa),
        "pod": float(pod),
        "far": float(far),
        "csi": float(csi),
        "lead_mean_h": float(np.mean(lead_times)) if lead_times else float("nan"),
        "lead_median_h": float(np.median(lead_times)) if lead_times else float("nan"),
        "lead_1h": int(sum(1 for x in lead_times if x == 1)),
        "lead_2h": int(sum(1 for x in lead_times if x == 2)),
        "lead_3h": int(sum(1 for x in lead_times if x == 3)),
    }
    return summary, ledger


def at_risk_3h_cooldown_warning(
    full_time: np.ndarray,
    full_dst: np.ndarray,
    issue_indices: np.ndarray,
    pred: np.ndarray,
    threshold: float,
    quiet_pre_hours: int = 24,
    cooldown_hours: int = 3,
    period_start: str = "2023-01-01T00",
    period_end: str = "2024-12-31T23",
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Offline At-Risk Sensitivity Analysis (fixed 3h chronological cooldown, strict 1-to-1 matching).

    - At-risk eligibility: issue time t is eligible iff ALL 24 hours ending at t ([t - 23 .. t],
      including current hour t) have finite obs > threshold.
    - Trigger: min(pred_h1(t), pred_h2(t), pred_h3(t)) <= threshold.
    - Fixed 3h chronological merge: issuing an alert at t suppresses t+1 and t+2 (next earliest alert at t+3).
    - Strict 1-to-1 matching: alert at t matches the earliest unmatched true first-crossing event in {t+1, t+2, t+3}.
    """
    events, _ = find_first_crossing_events(
        full_time, full_dst, issue_indices, threshold=threshold,
        quiet_pre_hours=quiet_pre_hours, period_start=period_start, period_end=period_end,
    )

    n_at_risk = 0
    raw_triggers: List[int] = []
    for k, t in enumerate(issue_indices):
        ti = int(t)
        if ti < quiet_pre_hours - 1:
            continue
        hist24 = full_dst[ti - quiet_pre_hours + 1 : ti + 1]  # [t-23 .. t], 24 consecutive hours including current t
        if not (np.all(np.isfinite(hist24)) and np.all(hist24 > threshold)):
            continue
        n_at_risk += 1
        if float(np.min(pred[k])) <= threshold:
            raw_triggers.append(ti)

    # Fixed 3h cooldown merge chronologically: if alert at t, next earliest alert is t + 3
    merged_alerts: List[int] = []
    next_allowed = -10**9
    for ta in raw_triggers:
        if ta >= next_allowed:
            merged_alerts.append(ta)
            next_allowed = ta + cooldown_hours

    # Strict 1-to-1 chronological matching
    used_events = set()
    ledger: List[Dict[str, object]] = []
    lead_times: List[int] = []

    for a_id, ta in enumerate(merged_alerts):
        matched_ev = None
        for ev_idx, t_e in enumerate(events):
            if ev_idx in used_events:
                continue
            if ta + 1 <= t_e <= ta + 3:
                matched_ev = ev_idx
                break
        if matched_ev is not None:
            used_events.add(matched_ev)
            t_e = events[matched_ev]
            lead = t_e - ta
            lead_times.append(int(lead))
            ledger.append(
                {
                    "record_type": "ALERT_HIT",
                    "alert_id": a_id + 1,
                    "alert_issue_utc": str(full_time[ta]),
                    "event_id": matched_ev + 1,
                    "event_time_utc": str(full_time[t_e]),
                    "event_obs_nT": float(full_dst[t_e]),
                    "lead_h": int(lead),
                }
            )
        else:
            ledger.append(
                {
                    "record_type": "ALERT_FALSE_ALARM",
                    "alert_id": a_id + 1,
                    "alert_issue_utc": str(full_time[ta]),
                    "event_id": None,
                    "event_time_utc": "",
                    "event_obs_nT": np.nan,
                    "lead_h": np.nan,
                }
            )

    for ev_idx, t_e in enumerate(events):
        if ev_idx not in used_events:
            ledger.append(
                {
                    "record_type": "EVENT_MISS",
                    "alert_id": None,
                    "alert_issue_utc": "",
                    "event_id": ev_idx + 1,
                    "event_time_utc": str(full_time[t_e]),
                    "event_obs_nT": float(full_dst[t_e]),
                    "lead_h": np.nan,
                }
            )

    hits = len(used_events)
    n_events = len(events)
    misses = n_events - hits
    n_alerts = len(merged_alerts)
    fa = n_alerts - hits
    pod = hits / n_events if n_events > 0 else float("nan")
    far = fa / n_alerts if n_alerts > 0 else 0.0
    csi = hits / (hits + misses + fa) if (hits + misses + fa) > 0 else float("nan")

    summary = {
        "protocol": "at_risk_24h_quiet_fixed_3h_cooldown_strict_1to1",
        "threshold_nT": float(threshold),
        "n_at_risk_hours": int(n_at_risk),
        "n_raw_triggers": int(len(raw_triggers)),
        "n_events": int(n_events),
        "hits": int(hits),
        "misses": int(misses),
        "n_alerts": int(n_alerts),
        "false_alarms": int(fa),
        "pod": float(pod),
        "far": float(far),
        "csi": float(csi),
        "lead_mean_h": float(np.mean(lead_times)) if lead_times else float("nan"),
        "lead_median_h": float(np.median(lead_times)) if lead_times else float("nan"),
        "lead_1h": int(sum(1 for x in lead_times if x == 1)),
        "lead_2h": int(sum(1 for x in lead_times if x == 2)),
        "lead_3h": int(sum(1 for x in lead_times if x == 3)),
    }
    return summary, ledger


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline 1-to-1 warning audit & at-risk 3h-cooldown sensitivity")
    parser.add_argument("--data", type=str, default="../../data/hourly_qc.npz")
    parser.add_argument("--preds", type=str, default="outputs/final_test/predictions_test.csv.gz")
    parser.add_argument("--out-dir", type=str, default="outputs/final_test")
    args = parser.parse_args()

    data_path = (EXP_ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    preds_path = (EXP_ROOT / args.preds).resolve() if not Path(args.preds).is_absolute() else Path(args.preds)
    out_dir = (EXP_ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)

    raw, _ = load_hourly_npz(data_path)
    full_time = raw["time"].astype("datetime64[h]")
    full_dst = raw["dst"].astype(np.float32)

    df = pd.read_csv(preds_path)
    # Map UTC timestamps cleanly to integer indices in full_time
    time_to_idx = {pd.Timestamp(t, tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"): i for i, t in enumerate(full_time)}

    models = list(dict.fromkeys(df["model"].tolist()))
    seeds = sorted(df["seed"].unique().tolist())

    frozen_rows = []
    frozen_ledgers = []
    atrisk_rows = []
    atrisk_ledgers = []

    for model_name in models:
        sub = df[df["model"] == model_name]
        # Build 3-seed ensemble mean prediction aligned by time_utc
        ens = (
            sub.groupby("time_utc", sort=True)[["pred_h1", "pred_h2", "pred_h3"]]
            .mean()
            .reset_index()
        )
        issue_idx = np.array([time_to_idx[t] for t in ens["time_utc"]], dtype=np.int64)
        order = np.argsort(issue_idx)
        issue_idx = issue_idx[order]
        pred_ens = ens[["pred_h1", "pred_h2", "pred_h3"]].to_numpy(dtype=np.float32)[order]

        for thr in (-50.0, -100.0):
            # A. Strict 1-to-1 audit of frozen 24h-merged protocol (pre_1h & pre_upto_3h)
            for mode in ("pre_1h", "pre_upto_3h"):
                s_fr, led_fr = strict_1to1_frozen_24h_audit(
                    full_time, full_dst, issue_idx, pred_ens, threshold=thr, mode=mode
                )
                frozen_rows.append({"model": model_name, "seed_basis": f"ensemble_mean_{seeds}", **s_fr})
                if model_name in ("gnn_dynamic_obs", "gnn_dynamic_perm", "nograph_station_gru", "obrien_mcpherron_2000"):
                    for row in led_fr:
                        frozen_ledgers.append({"model": model_name, "threshold_nT": thr, "mode": mode, **row})

            # B. Offline At-Risk 3h-cooldown sensitivity (3-seed ensemble mean + per-seed)
            s_ar, led_ar = at_risk_3h_cooldown_warning(full_time, full_dst, issue_idx, pred_ens, threshold=thr)
            atrisk_rows.append({"model": model_name, "seed_basis": f"ensemble_mean_{seeds}", **s_ar})
            if model_name in ("gnn_dynamic_obs", "gnn_dynamic_perm", "gnn_identity", "gnn_static_geo", "nograph_station_gru", "mlp_dst_sw", "ridge_dst_sw", "obrien_mcpherron_2000"):
                for row in led_ar:
                    atrisk_ledgers.append({"model": model_name, "threshold_nT": thr, **row})

            for s in seeds:
                subs = sub[sub["seed"] == s].sort_values("time_utc")
                idx_s = np.array([time_to_idx[t] for t in subs["time_utc"]], dtype=np.int64)
                ord_s = np.argsort(idx_s)
                idx_s = idx_s[ord_s]
                pred_s = subs[["pred_h1", "pred_h2", "pred_h3"]].to_numpy(dtype=np.float32)[ord_s]
                s_ars, _ = at_risk_3h_cooldown_warning(full_time, full_dst, idx_s, pred_s, threshold=thr)
                atrisk_rows.append({"model": model_name, "seed_basis": f"seed_{s}", **s_ars})

    pd.DataFrame(frozen_rows).to_csv(out_dir / "warning_audit_frozen_24h_summary.csv", index=False)
    pd.DataFrame(frozen_ledgers).to_csv(out_dir / "warning_audit_frozen_24h_ledger.csv", index=False)
    pd.DataFrame(atrisk_rows).to_csv(out_dir / "warning_at_risk_3h_cooldown_summary.csv", index=False)
    pd.DataFrame(atrisk_ledgers).to_csv(out_dir / "warning_at_risk_3h_cooldown_ledger.csv", index=False)

    print(f"[warning_audit] Saved strict 1-to-1 frozen & at-risk 3h-cooldown audit tables -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
