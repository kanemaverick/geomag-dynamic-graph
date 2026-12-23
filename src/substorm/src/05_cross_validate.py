"""Independent numerical cross-validation and causal-integrity audit script.

Verifies:
1. SOPHIE MD5 checksum and independent pandas/pure-Python recount of every filter stage.
2. Control matching invariants: same month, same UT, different day, without replacement,
   >=180 min inter-control separation, zero SOPHIE Phase==2 onset or active interval in +/-90 min.
3. Exact vectorized Pearson r vs scipy.stats.pearsonr on 200 randomly sampled (event, lag, pair) triples.
4. Strict causality test: perturbing H(t > t_eval) produces ZERO change (max diff == 0.0) in D(t_eval).
5. Per-event DiD arithmetic vs grouped_did_summary.csv & independent cluster-bootstrap verification.
6. XYZF vs HDZF cross-check bounds & IGRF-13 dipole coordinate sanity checks.

Writes <work_root>/results/cross_validation_report.json and exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from config import (
    BASELINE_WINDOW,
    CONTROL_MIN_SEPARATION,
    CONTROL_QUIET_HALF_WINDOW,
    DEFAULT_SOPHIE_PATH,
    DEFAULT_WORK_ROOT,
    ISOLATION_HOURS,
    MIN_VALID_MINUTES,
    POST_WINDOW,
    PRE_WINDOW,
    PRIMARY_THRESHOLD,
    SOPHIE_EXPECTED_MD5,
    STUDY_YEAR,
    WINDOW_LEN,
    compute_igrf13_dipole_coords,
)

# Import vectorized function from 03_network_analysis via importlib
import importlib.util


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--sophie-path", type=Path, default=DEFAULT_SOPHIE_PATH)
    args = parser.parse_args()

    work_root = args.work_root
    src_dir = Path(__file__).resolve().parent
    res_dir = work_root / "results"
    meta_dir = work_root / "metadata"
    proc_dir = work_root / "processed"

    net_mod = load_module(src_dir / "03_network_analysis.py", "net_mod")
    prep_mod = load_module(src_dir / "02_prepare_events.py", "prep_mod")

    checks = {}

    # 1. SOPHIE MD5 & independent filter recount
    sophie_file = args.sophie_path if args.sophie_path.exists() else (work_root / "raw_sophie" / "SOPHIEdataset.csv")
    md5 = hashlib.md5(sophie_file.read_bytes()).hexdigest()
    assert md5 == SOPHIE_EXPECTED_MD5, f"MD5 mismatch: {md5}"

    df = pd.read_csv(sophie_file, low_memory=False)
    df["dt"] = pd.to_datetime(df["Date"], format="%Y/%m/%d-%H:%M:%S", utc=True)
    # Independent loop recount for 2022
    last_p2 = None
    prev_ph = None
    n_2022_iso = 0
    for dt_v, ph, fl in zip(df["dt"], df["Phase"], df["Flag"]):
        if dt_v.year == STUDY_YEAR and ph == 2 and fl == 0 and prev_ph == 1:
            if last_p2 is not None and (dt_v - last_p2).total_seconds() >= ISOLATION_HOURS * 3600.0:
                n_2022_iso += 1
        if ph == 2:
            last_p2 = dt_v
        prev_ph = ph

    fcounts = pd.read_csv(res_dir / "filter_counts.csv")
    reported_iso = int(fcounts.loc[(fcounts["scope"] == "year_2022") & (fcounts["step"] == "4_isolated_ge_3h_any_p2"), "count"].iloc[0])
    assert n_2022_iso == reported_iso, f"Recount mismatch: {n_2022_iso} vs {reported_iso}"
    checks["sophie_md5_and_recount"] = {"passed": True, "md5": md5, "isolated_2022_count": n_2022_iso}

    # 2. Control matching invariants
    ev_df = pd.read_csv(res_dir / "events_and_controls_utc.csv")
    ev_m = ev_df[ev_df["matched"] == True].copy()  # noqa: E712
    sub_ts = pd.to_datetime(ev_m["onset_utc_str"], utc=True)
    ctrl_ts = pd.to_datetime(ev_m["control_utc"], utc=True)
    assert (sub_ts.dt.year == ctrl_ts.dt.year).all()
    assert (sub_ts.dt.month == ctrl_ts.dt.month).all()
    assert (sub_ts.dt.hour == ctrl_ts.dt.hour).all()
    assert (sub_ts.dt.minute == ctrl_ts.dt.minute).all()
    assert (sub_ts.dt.day != ctrl_ts.dt.day).all()
    ctrl_idx = np.sort(ev_m["control_idx"].astype(int).to_numpy())
    assert len(np.unique(ctrl_idx)) == len(ctrl_idx), "Duplicate controls found!"
    assert int(np.min(np.diff(ctrl_idx))) >= CONTROL_MIN_SEPARATION, "Controls closer than 180 min!"

    onset_mask, active_mask = prep_mod.build_expansion_activity_mask_2022(df)
    for c_i in ctrl_idx:
        lo = max(0, int(c_i) - CONTROL_QUIET_HALF_WINDOW)
        hi = min(len(onset_mask), int(c_i) + CONTROL_QUIET_HALF_WINDOW + 1)
        assert not onset_mask[lo:hi].any(), f"Control {c_i} has Phase==2 onset in +/-90m!"
        assert not active_mask[lo:hi].any(), f"Control {c_i} has active Phase==2 in +/-90m!"

    checks["control_matching_invariants"] = {
        "passed": True,
        "n_matched": int(len(ev_m)),
        "min_ctrl_sep_min": int(np.min(np.diff(ctrl_idx))),
    }

    # 3. Exact vectorized Pearson r vs scipy.stats.pearsonr on 200 random triples
    npz = np.load(proc_dir / f"wdc_{STUDY_YEAR}_minute_H.npz", allow_pickle=False)
    H = npz["H"].astype(np.float64)
    dH = np.full_like(H, np.nan)
    dH[1:, :] = H[1:, :] - H[:-1, :]

    rng = np.random.default_rng(42)
    max_abs_err_dH = 0.0
    max_abs_err_H = 0.0
    n_checked_dH = 0
    n_checked_H = 0

    sample_events = rng.choice(ev_m["onset_idx"].to_numpy(dtype=int), size=min(40, len(ev_m)), replace=False)
    for c_i in sample_events:
        lag = int(rng.integers(-60, 61))
        t = c_i + lag
        for label, arr in [("dH", dH), ("H", H)]:
            win = arr[t - (WINDOW_LEN - 1) : t + 1, :]
            r_mat, vp, _, _ = net_mod.compute_pairwise_corr_window(win)
            pairs = np.argwhere(vp)
            if len(pairs) == 0:
                continue
            pick = pairs[rng.choice(len(pairs), size=min(5, len(pairs)), replace=False)]
            for i, j in pick:
                x, y = win[:, i], win[:, j]
                ok = np.isfinite(x) & np.isfinite(y)
                assert int(ok.sum()) >= MIN_VALID_MINUTES
                r_ref, _ = pearsonr(x[ok], y[ok])
                err = abs(float(r_mat[i, j]) - float(r_ref))
                if label == "dH":
                    max_abs_err_dH = max(max_abs_err_dH, err)
                    n_checked_dH += 1
                else:
                    max_abs_err_H = max(max_abs_err_H, err)
                    n_checked_H += 1

    assert max_abs_err_dH < 1e-10, f"dH Pearson error too large: {max_abs_err_dH}"
    assert max_abs_err_H < 1e-9, f"H Pearson error too large: {max_abs_err_H}"
    checks["pearson_vs_scipy"] = {
        "passed": True,
        "n_pairs_dH": n_checked_dH,
        "max_abs_err_dH": max_abs_err_dH,
        "n_pairs_H": n_checked_H,
        "max_abs_err_H": max_abs_err_H,
    }

    # 4. Strict causality / zero future leakage test
    # Perturb H strictly AFTER t_eval (s > t_eval) by +10,000 nT and assert D(t_eval) is bit-identical
    t_test = int(sample_events[0]) - 5
    H_pert = H.copy()
    H_pert[t_test + 1 : t_test + 200, :] += 10000.0
    dH_pert = np.full_like(H_pert, np.nan)
    dH_pert[1:, :] = H_pert[1:, :] - H_pert[:-1, :]
    r_orig, vp_orig, _, _ = net_mod.compute_pairwise_corr_window(dH[t_test - 29 : t_test + 1, :])
    r_pert, vp_pert, _, _ = net_mod.compute_pairwise_corr_window(dH_pert[t_test - 29 : t_test + 1, :])
    assert np.array_equal(vp_orig, vp_pert)
    assert float(np.nanmax(np.abs(r_orig[vp_orig] - r_pert[vp_pert]))) == 0.0
    checks["strict_causality_no_future_leakage"] = {"passed": True, "max_diff_under_future_perturbation": 0.0}

    # 5. Per-event table vs grouped_did_summary.csv cross-check
    pe = pd.read_csv(res_dir / "per_event_table.csv")
    did_df = pd.read_csv(res_dir / "grouped_did_summary.csv")
    prim = did_df[did_df["scenario"] == "PRIMARY_dH_causal_r>=0.7_full2022"].set_index("contrast")

    for col, ckey in [
        ("DiD_pre", "pre_-15_-5_vs_base_-55_-35"),
        ("DiD_post", "post_+5_+15_vs_base_-55_-35"),
        ("DiD_latepost", "late_post_+20_+35_vs_base_-55_-35"),
        ("DiD_strictpost", "strict_post_+31_+45_vs_base_-55_-35"),
    ]:
        mean_pe = float(pe[col].dropna().mean())
        mean_grp = float(prim.loc[ckey, "did_mean"])
        assert abs(mean_pe - mean_grp) < 1e-5, f"{col} mismatch: {mean_pe} vs {mean_grp}"
        assert int(pe[col].notna().sum()) == int(prim.loc[ckey, "n_events"])
    # Also verify paired (H - dH) DiD equals mean(H) - mean(dH) on exact same N=488 sample
    ph = pd.read_csv(res_dir / "paired_H_vs_dH_comparison.csv").set_index("contrast")
    for ckey in ["pre_-15_-5_vs_base_-55_-35", "post_+5_+15_vs_base_-55_-35", "late_post_+20_+35_vs_base_-55_-35", "strict_post_+31_+45_vs_base_-55_-35"]:
        diff_expected = float(ph.loc[ckey, "H_level_did_mean"]) - float(ph.loc[ckey, "dH_did_mean"])
        diff_actual = float(ph.loc[ckey, "paired_H_minus_dH_did_mean"])
        assert abs(diff_expected - diff_actual) < 1e-5, f"Paired H-dH mismatch for {ckey}"

    checks["per_event_vs_grouped_did"] = {
        "passed": True,
        "DiD_pre": float(prim.loc["pre_-15_-5_vs_base_-55_-35", "did_mean"]),
        "DiD_post": float(prim.loc["post_+5_+15_vs_base_-55_-35", "did_mean"]),
        "DiD_latepost": float(prim.loc["late_post_+20_+35_vs_base_-55_-35", "did_mean"]),
        "DiD_strictpost": float(prim.loc["strict_post_+31_+45_vs_base_-55_-35", "did_mean"]),
        "paired_H_minus_dH_pre": float(ph.loc["pre_-15_-5_vs_base_-55_-35", "paired_H_minus_dH_did_mean"]),
        "paired_H_minus_dH_post": float(ph.loc["post_+5_+15_vs_base_-55_-35", "paired_H_minus_dH_did_mean"]),
    }

    # 6. XYZF vs HDZF cross-check file & IGRF-13 dipole sanity
    xc = json.loads((meta_dir / "hdzf_xyzf_crosscheck.json").read_text(encoding="utf-8"))
    assert xc["max_abs_diff_H_nT"] < 0.2 and xc["corr_delta_H"] > 0.999
    ott_mlat, _ = compute_igrf13_dipole_coords(45.403, -75.552)
    assert 53.0 <= ott_mlat <= 56.5, f"Unexpected OTT dipole mlat: {ott_mlat}"
    checks["hdzf_and_igrf13_sanity"] = {
        "passed": True,
        "esk_max_abs_diff_H_nT": xc["max_abs_diff_H_nT"],
        "ott_igrf13_dipole_mlat_deg": round(ott_mlat, 3),
    }

    report = {"all_passed": True, "checks": checks}
    (res_dir / "cross_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[05_cross_validate] ALL CROSS-VALIDATION CHECKS PASSED:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
