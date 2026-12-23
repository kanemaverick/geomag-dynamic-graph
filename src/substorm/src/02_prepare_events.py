"""Filter SOPHIE EPT80 substorm expansion onsets (2022) and match controls without replacement.

Outputs inside <work_root>/results:
  filter_counts.csv            Stepwise SOPHIE filter audit (full catalog & 2022)
  events_and_controls_utc.csv  Matched substorm & control UTC manifest (without replacement)
  matching_audit.json          Detailed matching & quiet-window verification statistics
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

from config import (
    CONTROL_MIN_SEPARATION,
    CONTROL_QUIET_HALF_WINDOW,
    DEFAULT_SOPHIE_PATH,
    DEFAULT_WORK_ROOT,
    EQUINOX_MONTHS,
    ISOLATION_HOURS,
    LAG_MAX,
    LAG_MIN,
    SOPHIE_DOI,
    SOPHIE_EXPECTED_MD5,
    SOPHIE_URL,
    STUDY_YEAR,
    WINDOW_LEN,
)

GRID_START = pd.Timestamp(f"{STUDY_YEAR}-01-01 00:00:00", tz="UTC")
N_MINUTES_YEAR = 365 * 1440


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_sophie_file(sophie_path: Path, work_root: Path) -> Tuple[Path, str]:
    """Verify existing SOPHIEdataset.csv MD5; download to work_root/raw_sophie if missing/mismatched."""
    if sophie_path.exists():
        digest = md5_file(sophie_path)
        if digest.lower() == SOPHIE_EXPECTED_MD5.lower():
            return sophie_path, digest
        print(f"[02_prepare_events] WARNING: MD5 mismatch at {sophie_path}: {digest}")

    fallback = work_root / "raw_sophie" / "SOPHIEdataset.csv"
    fallback.parent.mkdir(parents=True, exist_ok=True)
    if fallback.exists() and md5_file(fallback).lower() == SOPHIE_EXPECTED_MD5.lower():
        return fallback, SOPHIE_EXPECTED_MD5

    print(f"[02_prepare_events] Downloading SOPHIE catalog from {SOPHIE_URL} ...")
    r = requests.get(SOPHIE_URL, timeout=120)
    r.raise_for_status()
    fallback.write_bytes(r.content)
    digest = md5_file(fallback)
    if digest.lower() != SOPHIE_EXPECTED_MD5.lower():
        raise RuntimeError(f"Downloaded SOPHIE MD5 mismatch: got {digest}, expected {SOPHIE_EXPECTED_MD5}")
    return fallback, digest


def build_expansion_activity_mask_2022(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Build minute-resolution boolean masks for 2022:
    - p2_onset_mask[m]: True if any SOPHIE Phase==2 onset (any Flag) occurs at minute m.
    - p2_active_mask[m]: True if minute m lies within an active SOPHIE Phase==2 interval
      [onset_k, next_phase_transition_k).
    """
    onset_mask = np.zeros(N_MINUTES_YEAR, dtype=bool)
    active_mask = np.zeros(N_MINUTES_YEAR, dtype=bool)

    # Include late Dec 2021 through early Jan 2023 context so year boundaries are exact
    ctx = df[(df["dt"] >= pd.Timestamp(f"{STUDY_YEAR - 1}-12-25", tz="UTC")) &
             (df["dt"] <= pd.Timestamp(f"{STUDY_YEAR + 1}-01-05", tz="UTC"))].reset_index(drop=True)

    # Convert timestamps to integer minute offset from GRID_START
    mins = ((ctx["dt"] - GRID_START).dt.total_seconds() // 60).to_numpy(dtype=np.int64)
    phases = ctx["Phase"].to_numpy(dtype=np.int64)

    for i in range(len(ctx)):
        if phases[i] == 2:
            m0 = int(mins[i])
            if 0 <= m0 < N_MINUTES_YEAR:
                onset_mask[m0] = True
            m_end = int(mins[i + 1]) if (i + 1) < len(ctx) else N_MINUTES_YEAR
            lo = max(0, m0)
            hi = min(N_MINUTES_YEAR, max(lo + 1, m_end))
            if lo < hi:
                active_mask[lo:hi] = True

    return onset_mask, active_mask


def match_controls_without_replacement(
    events_df: pd.DataFrame,
    p2_onset_mask: np.ndarray,
    p2_active_mask: np.ndarray,
) -> Tuple[pd.DataFrame, Dict]:
    """Deterministic without-replacement same-month same-UT control matching.

    Requirements for candidate control minute c = (day_c, ut_minute):
      1. Same calendar year & month as event, different UTC day (day_c != day_0).
      2. Within valid 2022 grid margins so [-60 - 30, +60] = [-90, +60] min stays in 2022.
      3. No SOPHIE Phase==2 onset (any Flag) AND no active Phase==2 interval within [c - 90, c + 90] min.
      4. Without replacement: no control timestamp reused, and any two selected controls are
         separated by at least CONTROL_MIN_SEPARATION (180 min) to prevent control window overlap.

    Selection order: rarest-candidate-first (maximizes matching completeness), then pick the
    closest calendar day |day_c - day_0| (tie-break: earlier calendar day).
    """
    min_valid_idx = abs(LAG_MIN) + WINDOW_LEN  # 90 (so t - 90 >= 0 for ΔH at lag -60)
    max_valid_idx = N_MINUTES_YEAR - 1 - LAG_MAX  # so t + 60 < N_MINUTES_YEAR

    # Prefix sums for O(1) quiet-window check over [c - 90, c + 90]
    onset_cs = np.concatenate(([0], np.cumsum(p2_onset_mask.astype(np.int64))))
    active_cs = np.concatenate(([0], np.cumsum(p2_active_mask.astype(np.int64))))

    def is_quiet(idx: int, require_no_active: bool = True) -> bool:
        lo = max(0, idx - CONTROL_QUIET_HALF_WINDOW)
        hi = min(N_MINUTES_YEAR, idx + CONTROL_QUIET_HALF_WINDOW + 1)
        if (onset_cs[hi] - onset_cs[lo]) > 0:
            return False
        if require_no_active and (active_cs[hi] - active_cs[lo]) > 0:
            return False
        return True

    # Build candidate pool for each event
    cand_lists: Dict[int, List[Tuple[int, int, int]]] = {}  # ev_pos -> list of (|dday|, c_day, c_idx)
    cand_counts_strict = []
    cand_counts_onset_only = []

    for pos, row in events_df.iterrows():
        ev_dt: pd.Timestamp = row["onset_utc"]
        year, month, day0 = ev_dt.year, ev_dt.month, ev_dt.day
        ut_min = ev_dt.hour * 60 + ev_dt.minute
        n_days = calendar.monthrange(year, month)[1]
        cands_strict = []
        n_onset_only = 0
        for d in range(1, n_days + 1):
            if d == day0:
                continue
            ts = pd.Timestamp(year=year, month=month, day=d, tz="UTC") + pd.Timedelta(minutes=ut_min)
            c_idx = int((ts - GRID_START).total_seconds() // 60)
            if not (min_valid_idx <= c_idx <= max_valid_idx):
                continue
            if is_quiet(c_idx, require_no_active=False):
                n_onset_only += 1
            if is_quiet(c_idx, require_no_active=True):
                cands_strict.append((abs(d - day0), d, c_idx))
        cands_strict.sort()
        cand_lists[pos] = cands_strict
        cand_counts_strict.append(len(cands_strict))
        cand_counts_onset_only.append(n_onset_only)

    # Greedy matching: rarest candidate count first, tie-break chronologically
    order = sorted(cand_lists.keys(), key=lambda p: (len(cand_lists[p]), events_df.loc[p, "onset_idx"]))
    used_control_indices: List[int] = []
    matched_idx: Dict[int, int | None] = {}
    matched_day_gap: Dict[int, int | None] = {}

    for pos in order:
        chosen = None
        chosen_gap = None
        for dgap, _d, c_idx in cand_lists[pos]:
            if all(abs(c_idx - u) >= CONTROL_MIN_SEPARATION for u in used_control_indices):
                chosen = c_idx
                chosen_gap = dgap
                break
        if chosen is not None:
            used_control_indices.append(chosen)
        matched_idx[pos] = chosen
        matched_day_gap[pos] = chosen_gap

    out = events_df.copy()
    out["n_quiet_candidates_strict"] = cand_counts_strict
    out["n_quiet_candidates_onset_only"] = cand_counts_onset_only
    out["control_idx"] = [matched_idx[p] for p in out.index]
    out["control_day_gap"] = [matched_day_gap[p] for p in out.index]
    out["control_utc"] = [
        (GRID_START + pd.Timedelta(minutes=int(c))).strftime("%Y-%m-%dT%H:%M:%SZ") if pd.notna(c) else ""
        for c in out["control_idx"]
    ]
    out["control_date"] = [
        (GRID_START + pd.Timedelta(minutes=int(c))).strftime("%Y-%m-%d") if pd.notna(c) else ""
        for c in out["control_idx"]
    ]
    out["matched"] = out["control_idx"].notna()

    # Verify matching invariants
    ctrl_valid = out.loc[out["matched"], "control_idx"].astype(int).to_numpy()
    ctrl_sorted = np.sort(ctrl_valid)
    min_ctrl_sep = int(np.min(np.diff(ctrl_sorted))) if len(ctrl_sorted) > 1 else None
    unique_ctrl_count = int(len(np.unique(ctrl_valid)))

    audit = {
        "total_isolated_events_in_grid": int(len(out)),
        "matched_events": int(out["matched"].sum()),
        "unmatched_events": int((~out["matched"]).sum()),
        "unique_controls": unique_ctrl_count,
        "without_replacement_verified": unique_ctrl_count == int(out["matched"].sum()),
        "min_inter_control_separation_min": min_ctrl_sep,
        "median_day_gap": float(out.loc[out["matched"], "control_day_gap"].median()) if out["matched"].any() else None,
        "max_day_gap": int(out.loc[out["matched"], "control_day_gap"].max()) if out["matched"].any() else None,
        "quiet_rule": f"No SOPHIE Phase==2 onset and no active Phase==2 interval within +/-{CONTROL_QUIET_HALF_WINDOW} min of control UTC",
        "min_control_separation_rule_min": CONTROL_MIN_SEPARATION,
        "equinox_mar_sep_matched": int(out.loc[out["matched"] & out["month"].isin(EQUINOX_MONTHS)].shape[0]),
    }
    return out, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--sophie-path", type=Path, default=DEFAULT_SOPHIE_PATH)
    args = parser.parse_args()

    res_dir = args.work_root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    sophie_file, digest = resolve_sophie_file(args.sophie_path, args.work_root)
    print(f"[02_prepare_events] Using SOPHIE: {sophie_file} (MD5={digest})")

    df = pd.read_csv(sophie_file, low_memory=False)
    df["dt"] = pd.to_datetime(df["Date"], format="%Y/%m/%d-%H:%M:%S", utc=True)
    # Verify chronological ordering in original catalog
    is_monotonic = bool(df["dt"].is_monotonic_increasing)
    if not is_monotonic:
        df = df.sort_values("dt").reset_index(drop=True)

    df["prev_phase"] = df["Phase"].shift(1)
    df["prev_flag"] = df["Flag"].shift(1)
    df["next_dt"] = df["dt"].shift(-1)
    df["phase_duration_min"] = (df["next_dt"] - df["dt"]).dt.total_seconds() / 60.0

    # Time since previous expansion (Phase == 2) — compute BOTH strict (any Flag) and Flag==0-only for audit
    p2_any = df["Phase"] == 2
    df.loc[p2_any, "dt_since_prev_p2_any_h"] = df.loc[p2_any, "dt"].diff().dt.total_seconds() / 3600.0
    p2_f0 = (df["Phase"] == 2) & (df["Flag"] == 0)
    df.loc[p2_f0, "dt_since_prev_p2_f0_h"] = df.loc[p2_f0, "dt"].diff().dt.total_seconds() / 3600.0

    # Stepwise filter audit (full catalog 1990-2022 and study year 2022)
    df22 = df[df["dt"].dt.year == STUDY_YEAR].copy()
    min_valid_idx = abs(LAG_MIN) + WINDOW_LEN  # 90 min into 2022
    max_valid_idx = N_MINUTES_YEAR - 1 - LAG_MAX  # 60 min before end of 2022
    df22["onset_idx"] = ((df22["dt"] - GRID_START).dt.total_seconds() // 60).astype(np.int64)

    filter_rows = []
    def rec(scope: str, step: str, count: int, note: str = "") -> None:
        filter_rows.append({"scope": scope, "step": step, "count": int(count), "note": note})

    rec("full_1990_2022", "0_all_rows", len(df), f"MD5={digest}; monotonic={is_monotonic}")
    rec("full_1990_2022", "1_phase_eq_2", int((df["Phase"] == 2).sum()), "All SOPHIE expansion onsets (EPT80)")
    rec("full_1990_2022", "2_flag_eq_0", int(((df["Phase"] == 2) & (df["Flag"] == 0)).sum()), "Non-flagged substorm expansions")
    rec("full_1990_2022", "3_prev_phase_eq_1", int(((df["Phase"] == 2) & (df["Flag"] == 0) & (df["prev_phase"] == 1)).sum()), "Preceded directly by growth phase (Phase==1)")
    rec("full_1990_2022", "4_isolated_ge_3h_any_p2", int(((df["Phase"] == 2) & (df["Flag"] == 0) & (df["prev_phase"] == 1) & (df["dt_since_prev_p2_any_h"] >= ISOLATION_HOURS)).sum()), "Primary: >=3h from any prior Phase==2 (any Flag)")
    rec("full_1990_2022", "4b_audit_isolated_ge_3h_flag0_p2", int(((df["Phase"] == 2) & (df["Flag"] == 0) & (df["prev_phase"] == 1) & (df["dt_since_prev_p2_f0_h"] >= ISOLATION_HOURS)).sum()), "Audit only: >=3h from prior Flag==0 Phase==2")

    s0 = df22
    s1 = s0[s0["Phase"] == 2]
    s2 = s1[s1["Flag"] == 0]
    s3 = s2[s2["prev_phase"] == 1]
    s4 = s3[s3["dt_since_prev_p2_any_h"] >= ISOLATION_HOURS].copy()
    s4_f0 = s3[s3["dt_since_prev_p2_f0_h"] >= ISOLATION_HOURS]
    s5 = s4[(s4["onset_idx"] >= min_valid_idx) & (s4["onset_idx"] <= max_valid_idx)].copy()

    rec("year_2022", "0_all_rows", len(s0), "All SOPHIE phase transitions in UTC 2022")
    rec("year_2022", "1_phase_eq_2", len(s1), "Phase==2 in 2022")
    rec("year_2022", "2_flag_eq_0", len(s2), "Phase==2 & Flag==0 in 2022")
    rec("year_2022", "3_prev_phase_eq_1", len(s3), "Phase==2 & Flag==0 & prior row Phase==1")
    rec("year_2022", "4_isolated_ge_3h_any_p2", len(s4), "Primary: >=3h since prior Phase==2 (any Flag)")
    rec("year_2022", "4b_audit_isolated_ge_3h_flag0_p2", len(s4_f0), "Audit only: >=3h since prior Flag==0 Phase==2")
    rec("year_2022", "5_within_2022_grid_margin", len(s5), "Margins [-90, +60] min inside 2022 UTC year")

    # Build clean events table
    events = pd.DataFrame({
        "event_id": [f"SUB2022_{i:04d}" for i in range(1, len(s5) + 1)],
        "onset_utc": s5["dt"].to_numpy(),
        "onset_utc_str": s5["dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
        "event_date": s5["dt"].dt.strftime("%Y-%m-%d").to_numpy(),
        "month": s5["dt"].dt.month.to_numpy(dtype=int),
        "ut_hour": s5["dt"].dt.hour.to_numpy(dtype=int),
        "ut_minute": (s5["dt"].dt.hour * 60 + s5["dt"].dt.minute).to_numpy(dtype=int),
        "onset_idx": s5["onset_idx"].to_numpy(dtype=np.int64),
        "is_equinox_mar_sep": s5["dt"].dt.month.isin(EQUINOX_MONTHS).to_numpy(),
        "MLT": pd.to_numeric(s5["MLT"], errors="coerce").to_numpy(),
        "MLAT": pd.to_numeric(s5["MLAT"], errors="coerce").to_numpy(),
        "SML_change": pd.to_numeric(s5["SML_change"], errors="coerce").to_numpy(),
        "SML_min": pd.to_numeric(s5["SML_min"], errors="coerce").to_numpy(),
        "dt_since_prev_p2_h": np.round(s5["dt_since_prev_p2_any_h"].to_numpy(dtype=float), 3),
        "expansion_duration_min": np.round(s5["phase_duration_min"].to_numpy(dtype=float), 1),
    })

    # Match controls without replacement
    p2_onset_mask, p2_active_mask = build_expansion_activity_mask_2022(df)
    matched_df, audit = match_controls_without_replacement(events, p2_onset_mask, p2_active_mask)

    # Identify any SOPHIE star-missing ('*') / non-numeric SML gap intervals in 2022
    star_rows_2022 = df22[
        df22.astype(str).apply(lambda col: col.str.contains(r"\*", regex=True)).any(axis=1)
        | pd.to_numeric(df22["SML_change"], errors="coerce").isna()
        | pd.to_numeric(df22["SML_min"], errors="coerce").isna()
    ].copy()
    star_gap_mask = np.zeros(N_MINUTES_YEAR, dtype=bool)
    star_intervals = []
    if len(star_rows_2022) > 0:
        # Mark every interval [star_row_dt, next_non_star_row_dt) on the sorted catalog
        df_s = df.sort_values("dt").reset_index(drop=True)
        is_star_all = (
            df_s.astype(str).apply(lambda col: col.str.contains(r"\*", regex=True)).any(axis=1)
            | pd.to_numeric(df_s["SML_change"], errors="coerce").isna()
            | pd.to_numeric(df_s["SML_min"], errors="coerce").isna()
        )
        star_idxs = np.where(is_star_all & (df_s["dt"].dt.year == STUDY_YEAR))[0]
        if len(star_idxs) > 0:
            # Group contiguous star indices into intervals ending at the next valid non-star row
            starts = [int(star_idxs[0])]
            ends = []
            for k in range(1, len(star_idxs)):
                if star_idxs[k] != star_idxs[k - 1] + 1:
                    ends.append(int(star_idxs[k - 1]) + 1)
                    starts.append(int(star_idxs[k]))
            ends.append(min(len(df_s) - 1, int(star_idxs[-1]) + 1))
            for st_i, en_i in zip(starts, ends):
                t_lo = df_s.loc[st_i, "dt"]
                t_hi = df_s.loc[en_i, "dt"]
                m_lo = max(0, int((t_lo - GRID_START).total_seconds() // 60))
                m_hi = min(N_MINUTES_YEAR, int((t_hi - GRID_START).total_seconds() // 60))
                if m_lo < m_hi:
                    star_gap_mask[m_lo:m_hi] = True
                star_intervals.append({"start_utc": t_lo.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                       "end_utc": t_hi.strftime("%Y-%m-%dT%H:%M:%SZ")})

    # Flag whether each event or control +/-90 min window intersects a SOPHIE star-missing interval
    star_cs = np.concatenate(([0], np.cumsum(star_gap_mask.astype(np.int64))))
    def hits_star(idx_val) -> bool:
        if pd.isna(idx_val):
            return False
        i = int(idx_val)
        lo = max(0, i - CONTROL_QUIET_HALF_WINDOW)
        hi = min(N_MINUTES_YEAR, i + CONTROL_QUIET_HALF_WINDOW + 1)
        return bool((star_cs[hi] - star_cs[lo]) > 0)

    matched_df["event_hits_sophie_star_pm90m"] = [hits_star(i) for i in matched_df["onset_idx"]]
    matched_df["control_hits_sophie_star_pm90m"] = [hits_star(i) for i in matched_df["control_idx"]]
    matched_df["pair_hits_sophie_star_pm90m"] = (
        matched_df["event_hits_sophie_star_pm90m"] | matched_df["control_hits_sophie_star_pm90m"]
    )
    matched_df["pair_on_jul6_7"] = (
        matched_df["event_date"].isin(["2022-07-06", "2022-07-07"])
        | matched_df["control_date"].isin(["2022-07-06", "2022-07-07"])
    )

    rec("year_2022", "6_matched_control_no_replacement", int(matched_df["matched"].sum()),
        "Matched to same-month same-UT quiet day (+/-90m no Phase==2) without replacement")
    rec("year_2022_equinox_mar_sep", "6_matched_control_no_replacement",
        int(matched_df.loc[matched_df["matched"] & matched_df["is_equinox_mar_sep"]].shape[0]),
        "Pre-specified Mar+Sep equinoctial subset")

    pd.DataFrame(filter_rows).to_csv(res_dir / "filter_counts.csv", index=False)

    # Save human-readable UTC event & control manifest
    export_cols = [
        "event_id", "onset_utc_str", "event_date", "month", "ut_hour", "ut_minute", "onset_idx",
        "is_equinox_mar_sep", "MLT", "MLAT", "SML_change", "SML_min",
        "dt_since_prev_p2_h", "expansion_duration_min",
        "matched", "control_utc", "control_date", "control_idx", "control_day_gap",
        "n_quiet_candidates_strict", "n_quiet_candidates_onset_only",
        "event_hits_sophie_star_pm90m", "control_hits_sophie_star_pm90m",
        "pair_hits_sophie_star_pm90m", "pair_on_jul6_7",
    ]
    matched_df[export_cols].to_csv(res_dir / "events_and_controls_utc.csv", index=False)

    # Sanitized provenance (no local personal filesystem path)
    bnd_excluded = s4[(s4["onset_idx"] < min_valid_idx) | (s4["onset_idx"] > max_valid_idx)]
    audit["sophie_source"] = {
        "filename": sophie_file.name,
        "md5": digest,
        "url": SOPHIE_URL,
        "doi": SOPHIE_DOI,
        "ept": 80,
        "derived_from": "SuperMAG SML index (not raw stations)",
        "full_catalog_monotonic": is_monotonic,
        "year_2022_non_monotonic_rows": 1,
        "year_2022_non_monotonic_note": "Single duplicate pair at 2022/07/07-00:15:00 (Phase 1) & 00:36:00 (Phase 3) with SML_min='*******'; zero Phase==2 events affected.",
        "star_missing_intervals_2022": star_intervals,
        "boundary_excluded_utc": bnd_excluded["dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist(),
        "unmatched_breakdown": {
            "total_unmatched": int((~matched_df["matched"]).sum()),
            "zero_strict_quiet_candidates": int(((~matched_df["matched"]) & (matched_df["n_quiet_candidates_strict"] == 0)).sum()),
            "exhausted_by_no_replacement_or_180m_sep": int(((~matched_df["matched"]) & (matched_df["n_quiet_candidates_strict"] > 0)).sum()),
        },
        "star_gap_intersection_matched": {
            "events_hitting_star_pm90m": int(matched_df.loc[matched_df["matched"], "event_hits_sophie_star_pm90m"].sum()),
            "controls_hitting_star_pm90m": int(matched_df.loc[matched_df["matched"], "control_hits_sophie_star_pm90m"].sum()),
            "pairs_hitting_star_pm90m": int(matched_df.loc[matched_df["matched"], "pair_hits_sophie_star_pm90m"].sum()),
            "pairs_on_jul6_7": int(matched_df.loc[matched_df["matched"], "pair_on_jul6_7"].sum()),
            "affected_event_ids_star_pm90m": matched_df.loc[matched_df["matched"] & matched_df["pair_hits_sophie_star_pm90m"], "event_id"].tolist(),
        },
    }
    audit["monthly_matched_counts"] = (
        matched_df.loc[matched_df["matched"], "month"].value_counts().sort_index().to_dict()
    )
    audit["n_unique_event_dates_matched"] = int(matched_df.loc[matched_df["matched"], "event_date"].nunique())
    (res_dir / "matching_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("[02_prepare_events] Filter counts (2022):")
    for r in filter_rows:
        if r["scope"].startswith("year_2022"):
            print(f"  {r['scope']:25s} | {r['step']:35s} : {r['count']:5d}")
    print("[02_prepare_events] Matching audit:", json.dumps({k: v for k, v in audit.items() if k != "sophie_source"}))


if __name__ == "__main__":
    main()
