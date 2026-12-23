#!/usr/bin/env python3
"""Additive verification + per-pair/per-station deletion tables for the post-hoc station-influence diagnostic.

Reads frozen primary results (never writes to them) and writes ONLY to
`results/station_influence/` and `../../evidence/physics/station_influence/`.

Outputs
  verify_checks.csv            PASS/FAIL list of independent cross-checks (cache vs primary topology, brute-force
                               column deletion vs fast subtraction, S1-S4 vs primary snapshot files, frozen-file hashes,
                               module LOSO means vs independently re-derived means).
  pair_station_deletion.csv    49 pairs x {quiet, at_risk} x 68 stations: DiD (Pre[-3,-1]-Far[-24,-15], storm minus
                               control) of total density and cross-latitude density, original vs station deleted.
  s2_station_deletion.csv      Snapshot S2 (window ending 2024-05-10 18:00 UTC): cross-latitude edge count after deleting
                               each station, one at a time.
  s2_lrv_edge_list.csv         The S2 cross-latitude edges from the frozen primary snapshot_edges.csv with endpoint check.
This is a case-driven post-hoc diagnostic; no anomaly or causal claim is made.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np
import pandas as pd

from geomag_physics.io_data import compute_horizontal_H, compute_hourly_diff, load_hourly_npz
from geomag_physics.network import (
    HIGH_MLAT_MIN,
    compute_topology_from_corr,
    compute_window_correlation,
)
from geomag_physics.station_influence import build_hour_graph_cache

PRE = (-3, -2, -1)
FAR = tuple(range(-24, -14))
SEED = 20261223


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_dir_files(d: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(d.iterdir()) if p.is_file()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("../data/hourly_qc.npz"))
    ap.add_argument("--primary-results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/station_influence"))
    ap.add_argument("--evidence", type=Path, default=Path("../../evidence/physics/station_influence"))
    ap.add_argument("--no-evidence-copy", action="store_true")
    ap.add_argument("--n-bruteforce-hours", type=int, default=25)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pr = args.primary_results

    frozen_before = hash_dir_files(pr)
    checks: list[dict[str, object]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    ds = load_hourly_npz(args.data)
    dH = compute_hourly_diff(compute_horizontal_H(ds.B))  # no step masks: none fall in 2023-2024
    codes, mlat = ds.codes, ds.mlat
    n_s = codes.size
    lrv = int(np.flatnonzero(codes == "LRV")[0])

    events_all = pd.read_csv(pr / "events_dst50.csv")
    ev = events_all[events_all["is_nonoverlap_48h"] == True].reset_index(drop=True)  # noqa: E712
    quiet = pd.read_csv(pr / "controls_dst50_nonoverlap.csv").set_index("event_id")
    atrisk = pd.read_csv(pr / "controls_at_risk_dst50_nonoverlap.csv").set_index("event_id")
    snap = pd.read_csv(pr / "snapshot_summary.csv")
    snap_edges = pd.read_csv(pr / "snapshot_edges.csv")
    add(
        "pair_counts",
        len(ev) == 49 and len(quiet) == 49 and len(atrisk) == 49
        and bool(quiet["matched"].all()) and bool(atrisk["matched"].all()),
        f"events={len(ev)}, quiet={len(quiet)}, at_risk={len(atrisk)}, all matched",
    )

    storm_t = ev["t_idx"].to_numpy(np.int64)
    q_t = quiet.loc[ev["event_id"], "control_t_idx"].to_numpy(np.int64)
    a_t = atrisk.loc[ev["event_id"], "control_t_idx"].to_numpy(np.int64)
    t_needed = sorted({int(c) + lg for c in np.r_[storm_t, q_t, a_t] for lg in PRE + FAR})
    cache = build_hour_graph_cache(dH, mlat, t_needed, threshold=0.7)

    # --- Check 1: cache equals frozen primary hourly topology (raw, r>=0.7) on every evaluation hour
    topo = pd.read_csv(
        pr / "hourly_topology_2020_2024.csv.gz",
        usecols=["t_idx", "raw_t70_n_edges", "raw_t70_n_possible_edges", "raw_t70_n_edges_hl", "raw_t70_n_possible_hl",
                 "raw_t70_n_high", "raw_t70_n_low"],
    ).set_index("t_idx")
    bad = 0
    for t, hc in cache.items():
        r = topo.loc[t]
        if (int(r["raw_t70_n_edges"]), int(r["raw_t70_n_possible_edges"]), int(r["raw_t70_n_edges_hl"]),
                int(r["raw_t70_n_possible_hl"]), int(r["raw_t70_n_high"]), int(r["raw_t70_n_low"])) != (
                hc.n_edges, hc.n_poss, hc.n_edges_hl, hc.n_poss_hl, hc.n_high_active, hc.n_low_active):
            bad += 1
    add("cache_vs_primary_hourly_topology", bad == 0, f"{len(cache)} evaluation hours compared, {bad} mismatches")

    # --- Check 2: fast LOSO subtraction == literal column deletion + full recompute on real data
    rng = np.random.default_rng(SEED)
    hours = sorted(rng.choice(np.array(sorted(cache)), size=min(args.n_bruteforce_hours, len(cache)), replace=False))
    s2_t = int(snap.loc[snap["snapshot_id"] == "S2", "t_idx"].iloc[0])
    hours = sorted(set(int(h) for h in hours) | {s2_t})
    cache_extra = build_hour_graph_cache(dH, mlat, [s2_t], threshold=0.7)
    cache_all = {**cache, **cache_extra}
    n_cmp, n_bad = 0, 0
    for t in hours:
        hc = cache_all[t]
        win = dH[t - 11 : t + 1]
        stations = range(n_s) if t == s2_t else sorted(set(rng.choice(n_s, 8, replace=False).tolist()) | {lrv})
        for k in stations:
            keep = np.arange(n_s) != k
            tp = compute_topology_from_corr(compute_window_correlation(win[:, keep], min_common=10), mlat=mlat[keep],
                                            threshold=0.7)
            e_all, p_all = hc.n_edges - hc.deg_all[k], hc.n_poss - hc.deg_valid[k]
            e_hl, p_hl = hc.n_edges_hl - hc.deg_hl[k], hc.n_poss_hl - hc.deg_valid_hl[k]
            ok = (int(tp["n_edges"]), int(tp["n_possible_edges"]), int(tp["n_edges_hl"]),
                  int(tp["n_possible_hl"])) == (int(e_all), int(p_all), int(e_hl), int(p_hl))
            n_cmp += 1
            n_bad += 0 if ok else 1
    add("fast_LOSO_vs_bruteforce_column_deletion", n_bad == 0,
        f"{len(hours)} hours (incl. S2 with all 68 stations), {n_cmp} (hour,station) comparisons, {n_bad} mismatches")

    # --- Check 3: S1-S4 original counts vs primary snapshot_summary / snapshot_edges, S2 edge endpoint list
    s14 = pd.read_csv(args.out / "s1_s4_lrv_l1o_polarity.csv") if (args.out / "s1_s4_lrv_l1o_polarity.csv").exists() else None
    if s14 is not None:
        o = s14[s14["variant"] == "original_12h_raw"].set_index("snapshot_id")
        sm = snap.set_index("snapshot_id")
        ok = all(
            int(o.loc[s, "n_edges_pos_t70"]) == int(sm.loc[s, "n_edges_t70"])
            and int(o.loc[s, "n_edges_hl_pos_t70"]) == int(sm.loc[s, "n_edges_hl_t70"])
            for s in sm.index
        )
        add("S1_S4_original_counts_vs_primary_summary", ok,
            "; ".join(f"{s}: {int(o.loc[s,'n_edges_pos_t70'])} total / {int(o.loc[s,'n_edges_hl_pos_t70'])} cross-lat" for s in sm.index))
    se = snap_edges[(snap_edges["snapshot_id"] == "S2") & (snap_edges["is_cross_lat_hl"] == True)].copy()  # noqa: E712
    se["lrv_endpoint"] = (se["code_u"] == "LRV") | (se["code_v"] == "LRV")
    se.to_csv(args.out / "s2_lrv_edge_list.csv", index=False)
    add("S2_cross_lat_edges_all_incident_to_LRV", len(se) == 19 and bool(se["lrv_endpoint"].all()),
        f"{len(se)} cross-latitude edges in frozen snapshot_edges.csv, {int(se['lrv_endpoint'].sum())} incident to LRV")

    # --- Per-station S2 deletion table
    hc = cache_all[s2_t]
    rows = []
    for k in range(n_s):
        ab = abs(mlat[k])
        band = "high_ge60" if ab >= HIGH_MLAT_MIN else ("low_lt40" if ab < 40 else "mid_40_60")
        rows.append({"code": str(codes[k]), "band": band, "active_at_S2": bool(hc.active_mask[k]),
                     "orig_cross_lat_edges": hc.n_edges_hl, "cross_lat_edges_incident": int(hc.deg_hl[k]),
                     "cross_lat_edges_after_delete": int(hc.n_edges_hl - hc.deg_hl[k]),
                     "total_edges_orig": hc.n_edges, "total_edges_after_delete": int(hc.n_edges - hc.deg_all[k]),
                     "n_high_active_after_delete": int(hc.n_high_active - (1 if (hc.active_mask[k] and band == "high_ge60") else 0))})
    s2_df = pd.DataFrame(rows).sort_values("cross_lat_edges_incident", ascending=False)
    s2_df.to_csv(args.out / "s2_station_deletion.csv", index=False)
    add("S2_deleting_non_LRV_stations_leaves_LRV_edges",
        int(s2_df[s2_df["code"] != "LRV"]["cross_lat_edges_incident"].max()) <= 1,
        f"max cross-lat edges removed by a single non-LRV station = "
        f"{int(s2_df[s2_df['code'] != 'LRV']['cross_lat_edges_incident'].max())}; deleting LRV leaves "
        f"{int(s2_df[s2_df['code']=='LRV']['cross_lat_edges_after_delete'].iloc[0])}")

    # --- Per-pair, per-station deletion (independent re-derivation of the module's LOSO)
    def hour_vals(t: int):
        h = cache[t]
        r = h.n_edges / h.n_poss if h.n_poss else np.nan
        rh = h.n_edges_hl / h.n_poss_hl if h.n_poss_hl else np.nan
        pm, em = h.n_poss - h.deg_valid, h.n_edges - h.deg_all
        pq, eq = h.n_poss_hl - h.deg_valid_hl, h.n_edges_hl - h.deg_hl
        rl = np.where(pm > 0, em / np.maximum(pm, 1), np.nan)
        rhl = np.where(pq > 0, eq / np.maximum(pq, 1), np.nan)
        return r, rh, rl, rhl

    HV = {t: hour_vals(t) for t in cache}

    def wmean(center: int, lags, which: int):
        a = np.array([HV[center + lg][which] for lg in lags], dtype=float)
        if a.ndim == 1:
            return np.nan if not np.isfinite(a).any() else float(np.nanmean(a))
        with np.errstate(invalid="ignore"):
            return np.nanmean(a, axis=0)

    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    def did(sc: int, cc: int, which: int):
        return (wmean(sc, PRE, which) - wmean(sc, FAR, which)) - (wmean(cc, PRE, which) - wmean(cc, FAR, which))

    long_rows = []
    per_pair_means: dict[tuple[str, str], np.ndarray] = {}
    for ctype, ctimes in (("quiet", q_t), ("at_risk", a_t)):
        acc_r = np.full((len(ev), n_s), np.nan)
        acc_h = np.full((len(ev), n_s), np.nan)
        for i, (sc, cc) in enumerate(zip(storm_t, ctimes)):
            d_r0, d_h0 = did(int(sc), int(cc), 0), did(int(sc), int(cc), 1)
            d_r, d_h = did(int(sc), int(cc), 2), did(int(sc), int(cc), 3)
            acc_r[i], acc_h[i] = d_r, d_h
            for k in range(n_s):
                long_rows.append({
                    "control_type": ctype, "event_id": int(ev["event_id"].iloc[i]), "code": str(codes[k]),
                    "did_rho_orig": d_r0, "did_rho_deleted": d_r[k], "delta_did_rho": d_r[k] - d_r0,
                    "did_rho_hl_orig": d_h0, "did_rho_hl_deleted": d_h[k], "delta_did_rho_hl": d_h[k] - d_h0,
                })
        per_pair_means[(ctype, "rho")] = acc_r
        per_pair_means[(ctype, "rho_hl")] = acc_h
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(args.out / "pair_station_deletion.csv", index=False, float_format="%.6g")

    loso = pd.read_csv(args.out / "loso_station_influence.csv") if (args.out / "loso_station_influence.csv").exists() else None
    if loso is not None:
        mx = 0.0
        for ctype, ccol, col in (("quiet", "quiet_did_rho_loso", "rho"), ("at_risk", "at_risk_did_rho_loso", "rho"),
                                 ("quiet", "quiet_did_rho_hl_loso", "rho_hl"), ("at_risk", "at_risk_did_rho_hl_loso", "rho_hl")):
            mine = np.nanmean(per_pair_means[(ctype, col)], axis=0)
            mx = max(mx, float(np.nanmax(np.abs(mine - loso[ccol].to_numpy()))))
        add("pair_table_means_equal_module_LOSO", mx < 1e-12, f"max |difference| over 68 stations x 4 metrics = {mx:.2e}")

    # --- Per-station per-pair influence summary for LRV vs rest (compact answer to 'hub controls cross-lat?')
    summ = []
    for ctype in ("quiet", "at_risk"):
        sub = long_df[(long_df["control_type"] == ctype)]
        piv = sub.pivot(index="event_id", columns="code", values="delta_did_rho_hl")
        orig = sub[sub["code"] == "LRV"].set_index("event_id")["did_rho_hl_orig"]
        for code in ("LRV",):
            d = piv[code]
            summ.append({"control_type": ctype, "station_deleted": code,
                         "n_pairs": int(d.notna().sum()),
                         "n_pairs_orig_did_rho_hl_positive": int((orig > 0).sum()),
                         "mean_orig_did_rho_hl": float(orig.mean()),
                         "mean_did_rho_hl_after_delete": float((orig + d).mean()),
                         "median_abs_pair_change": float(d.abs().median()),
                         "max_abs_pair_change": float(d.abs().max()),
                         "pair_event_id_of_max_change": int(d.abs().idxmax()),
                         "n_pairs_sign_flip": int(((orig > 0) != ((orig + d) > 0)).sum())})
        others = piv.drop(columns=["LRV"]).abs()
        summ[-1]["max_abs_pair_change_any_non_LRV_station"] = float(np.nanmax(others.to_numpy()))
        summ[-1]["non_LRV_station_with_max_pair_change"] = str(others.max().idxmax())
    pd.DataFrame(summ).to_csv(args.out / "lrv_pair_deletion_summary.csv", index=False)

    # --- Frozen primary files untouched
    frozen_after = hash_dir_files(pr)
    changed = [n for n, h in frozen_before.items() if frozen_after.get(n) != h]
    add("primary_results_unchanged_during_run", not changed,
        f"{len(frozen_before)} files in results/ hashed before/after; changed={changed}")

    pd.DataFrame(checks).to_csv(args.out / "verify_checks.csv", index=False)
    for c in checks:
        print(f"[{c['status']}] {c['check']}: {c['detail']}")

    if not args.no_evidence_copy:
        args.evidence.mkdir(parents=True, exist_ok=True)
        for fn in ("verify_checks.csv", "pair_station_deletion.csv", "s2_station_deletion.csv", "s2_lrv_edge_list.csv",
                   "lrv_pair_deletion_summary.csv"):
            shutil.copy2(args.out / fn, args.evidence / fn)
        code_dir = args.evidence / "code"
        code_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).resolve(), code_dir / "verify_station_influence.py")
    if any(c["status"] == "FAIL" for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
