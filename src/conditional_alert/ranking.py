"""The fixed R01 development-only judge. It needs no hourly predictions."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite

import numpy as np

from conditional_alert.policy import DEV, GRID, SHIFTS, check

SYSTEM_FIELDS = tuple((
    "fold,year,period,rule,variant,role,model,m,r,c,perturb,wait_status,hist_hash,fold_hash,status,"
    "n_events,n_hours,n_eligible,val11_raw,val11_issued,val11_false,val11_budget_ok,val_combo_raw,"
    "val_combo_issued,val_combo_false,val_combo_within_104_10,raw,raw_bad,issued,issue_rate,early,"
    "two,hits,missed,false,g_false,other_false,stale,soon,blocked,j_blocked_hits,j_blocked_early,"
    "j_lost_hits,j_lost_early,gained_vs_j,lost_vs_j,d_early_a,d_hits_a,d_gfalse_a,d_otherfalse_a,"
    "d_rawbad_a,d_early_j,d_hits_j,d_false_j,d_early_noV,d_hits_noV,d_false_noV,raw_cap_ok,"
    "a_year_ok,j_false_ok,j_year_ok,fail_codes"
).split(","))
check(len(set(SYSTEM_FIELDS)) == len(SYSTEM_FIELDS) == 62, "table B contract")
DIFF_A = {"early": "d_early_a", "hits": "d_hits_a", "g_false": "d_gfalse_a",
          "other_false": "d_otherfalse_a", "raw_bad": "d_rawbad_a"}
DIFF_J = {x: f"d_{x}_j" for x in ("early", "hits", "false")}
METRICS = ("early", "hits", "false", "raw_bad")
DIRECTIONS = {"d_early_a": 1, "d_hits_a": 1, "d_gfalse_a": -1, "d_otherfalse_a": -1,
              "d_rawbad_a": -1, "d_false_j": -1, "d_early_j": 1, "d_hits_j": 1}
TRIALS = tuple(k for k in SHIFTS if k != "base")
RANK_FIELDS = ("a_fail_years", "j_false_years", "gain_years", "stable",
               "loo_min_a", "early", "hits", "false", "raw_bad", "m", "r")


def compare(counts, a, j, no_v=None):
    """Signed deltas plus annual decisions. Missing noV is NA, never zero."""
    d = {col: counts[field]-ref[field] for ref, cols in ((a, DIFF_A), (j, DIFF_J))
         for field, col in cols.items()}
    for key in DIFF_J:
        d[f"d_{key}_noV"] = None if no_v is None else counts[key]-no_v[key]
    d.update(annual_checks(dict(d, raw=counts["raw"])))
    return d


def annual_checks(row):
    failed = [col for col, sign in DIRECTIONS.items() if sign*row[col] < 0]
    if row["raw"] > 104:
        failed.append("raw_gt104")
    return dict(raw_cap_ok=row["raw"] <= 104,
                a_year_ok=not set(failed).intersection(DIFF_A.values()),
                j_false_ok="d_false_j" not in failed,
                j_year_ok=not set(failed).intersection(DIFF_J.values()),
                fail_codes="|".join(failed))


def _valid(row):
    required = ("raw", *METRICS, *DIRECTIONS)
    return (row.get("status") == "ok" and row.get("wait_status") in ("ok", "no_wait_support")
            and row.get("val11_budget_ok") is True
            and all(type(row.get(k)) is int for k in required)
            and 0 <= row["early"] <= row["hits"] and 0 <= row["raw_bad"] <= row["raw"]
            and 0 <= row["false"] and row["hits"]+row["false"] <= row["raw"])


def _years(rows):
    yrs, seen = {}, set()
    for q in rows:
        y = q["year"]
        check(y in DEV and q["period"] == "dev" and q["fold"] == f"F{y}",
              "only the seven development folds may be ranked")
        check(y not in seen, "duplicate development year")
        seen.add(y)
        if _valid(q):
            # Always recompute the decisions from counts and deltas.
            yrs[y] = dict(q, **annual_checks(q))
    return yrs


def _trial(rows, m, r, perturb):
    yrs = _years(rows)
    reasons = []
    for y in DEV:
        if y not in yrs:
            reasons.append(f"{y}/missing_or_invalid")
        else:
            codes = yrs[y]["fail_codes"].split("|")
            reasons.extend(f"{y}/{code}" for code in codes
                           if code in DIFF_A.values() or code == "raw_gt104")
    complete = len(yrs) == len(DEV)
    return dict(m=m, r=r, perturb=perturb, dc=SHIFTS[perturb][0], dr=SHIFTS[perturb][1],
                complete=complete, passed=not reasons if complete else None,
                failures="|".join(reasons))


def _candidate(rows, trials, m, r):
    yrs = _years(rows)
    missing = [y for y in DEV if y not in yrs]
    failed = [f"{y}/{v}" for y in sorted(yrs) for v in yrs[y]["fail_codes"].split("|") if v]
    flags = [f"{y}/missing_or_invalid" for y in missing] + failed
    absent = [t["perturb"] for t in trials if not t["complete"]]
    flags.extend(f"{s}/missing_or_invalid" for s in absent)
    item = dict(m=m, r=r, rank=None, status="invalid", development_pass=False,
                annual_review="|".join(flags), dev_failures="", **dict.fromkeys(
                    RANK_FIELDS[:-2]+("d_early_a", "d_hits_j", "d_early_j", "d_false_j",
                                      "cap_years", "no_wait_years", "j_strict_fail_years")))
    if missing or absent:
        item["dev_failures"] = "incomplete_evidence"
        return item
    items = [yrs[y] for y in DEV]
    total = {k: sum(q[k] for q in items) for k in
             (*METRICS, "d_early_a", "d_hits_j", "d_early_j", "d_false_j")}
    item.update(total)
    item.update(cap_years=sum(not q["raw_cap_ok"] for q in items),
                no_wait_years=sum(q["wait_status"] == "no_wait_support" for q in items),
                a_fail_years=sum(not q["a_year_ok"] for q in items),
                j_false_years=sum(not q["j_false_ok"] for q in items),
                j_strict_fail_years=sum(not q["j_year_ok"] for q in items),
                gain_years=sum(q["d_early_a"] > 0 for q in items),
                stable=sum(t["passed"] for t in trials),
                loo_min_a=total["d_early_a"]-max(q["d_early_a"] for q in items))
    reasons = [name for name, bad in (
        ("A_year", item["a_fail_years"]), ("J_FA", item["j_false_years"]),
        ("cap", item["cap_years"]), ("A_gain_years_lt3", item["gain_years"] < 3),
        ("A_gain_lt5", item["d_early_a"] < 5), ("J_hits", item["d_hits_j"] < 0),
        ("stable_lt3", item["stable"] < 3)) if bad]
    item.update(status="eliminated_cap" if item["cap_years"] else "ranked",
                development_pass=not reasons, dev_failures="|".join(reasons))
    return item


def rank_key(q):
    return tuple(sign*q[name] for name, sign in zip(
        RANK_FIELDS, (-1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1), strict=True))


def judge(rows):
    """Rank the fixed grid once. No fallback to a runner-up if rank one fails."""
    parts = defaultdict(list)
    for row in rows:
        check(row["year"] in DEV and row["period"] == "dev", "non-development row")
        if row["rule"] != "cool3" or row["role"] not in ("candidate", "perturbation"):
            continue
        check(row["variant"] == "main" and row["model"] == "J+11" and
              (row["m"], row["r"]) in GRID and row["perturb"] in SHIFTS and
              (row["role"] == "candidate") == (row["perturb"] == "base"),
              "non-grid rank input")
        parts[row["m"], row["r"], row["perturb"]].append(row)
    summary, perturbations = [], []
    for m, r in GRID:
        trials = [_trial(parts[m, r, name], m, r, name) for name in TRIALS]
        perturbations.extend(trials)
        summary.append(_candidate(parts[m, r, "base"], trials, m, r))
    incomplete = any(q["status"] == "invalid" for q in summary)
    ranked = [] if incomplete else sorted((q for q in summary if q["status"] == "ranked"),
                                          key=rank_key, reverse=True)
    for rank, item in enumerate(ranked, 1):
        item["rank"] = rank
    best = ranked[0] if ranked else None
    status = ("insufficient_evidence" if incomplete else "all_eliminated" if not best else
              "development_pass" if best["development_pass"] else "diagnostic_only")
    decision = dict(period="dev", years=list(DEV), status=status, rank_one=best,
                    development_pass=status == "development_pass",
                    candidate_for_hub_review=({"m": best["m"], "r": best["r"]}
                                              if status == "development_pass" else None),
                    frozen=False, station_attribution=False)
    return summary, perturbations, decision


def paired_interval(deltas):
    """Paired annual sum, not an iid-hour interval. Every year has equal weight."""
    check(set(deltas) == set(DEV), "incomplete series for paired resampling")
    d = np.array([deltas[y] for y in DEV], dtype=float)
    check(d.shape == (len(DEV),) and all(isfinite(x) for x in d), "missing paired value")
    indices = np.random.default_rng(42).integers(len(d), size=(5000, len(d)))
    lo, hi = np.quantile(d[indices].sum(axis=1), [.025, .975])
    return dict(net=float(d.sum()), loo_min=float(d.sum()-d.max()),
                q025=float(lo), q975=float(hi), draws=5000, seed=42)
