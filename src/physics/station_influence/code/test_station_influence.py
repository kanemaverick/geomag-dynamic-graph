"""Unit tests for post-hoc station-influence LOSO, high-lat concentration, and polarity checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from geomag_physics.network import compute_topology_from_corr, compute_window_correlation
from geomag_physics.station_influence import (
    build_hour_graph_cache,
    compute_loso_station_influence,
    compute_pre3_highlat_concentration,
    compute_s1_s4_lrv_l1o_and_polarity,
)


def test_loso_exact_equivalence_to_recomputing_without_station() -> None:
    """Fast O(N) LOSO subtraction must match literally deleting column k and recomputing from scratch."""
    rng = np.random.default_rng(20260510)
    n_t, n_s = 30, 8
    mlat = np.array([70.0, 65.0, 62.0, 50.0, 48.0, 20.0, 15.0, -10.0])
    dH = rng.normal(0.0, 5.0, size=(n_t, n_s))
    # Inject shared signal into stations 0, 5, 6 and opposite-sign signal into station 1
    common = rng.normal(0.0, 20.0, size=n_t)
    dH[:, 0] += common
    dH[:, 5] += common
    dH[:, 6] += common
    dH[:, 1] -= common
    # Add some NaNs so dynamic valid pairs vary
    dH[15:17, 2] = np.nan
    dH[18, 7] = np.nan

    t_check = 25
    cache = build_hour_graph_cache(dH, mlat, [t_check], window=12, min_common=10, threshold=0.7)
    hc = cache[t_check]

    win_full = dH[t_check - 11 : t_check + 1]
    for k in range(n_s):
        keep = np.arange(n_s) != k
        wres_k = compute_window_correlation(win_full[:, keep], min_common=10)
        topo_k = compute_topology_from_corr(wres_k, mlat=mlat[keep], threshold=0.7)

        p_minus = hc.n_poss - hc.deg_valid[k]
        e_minus = hc.n_edges - hc.deg_all[k]
        rho_fast = (e_minus / p_minus) if p_minus > 0 else np.nan

        phl_minus = hc.n_poss_hl - hc.deg_valid_hl[k]
        ehl_minus = hc.n_edges_hl - hc.deg_hl[k]
        rho_hl_fast = (ehl_minus / phl_minus) if phl_minus > 0 else np.nan

        assert rho_fast == pytest.approx(topo_k["edge_density"], abs=1e-14)
        assert rho_hl_fast == pytest.approx(topo_k["cross_lat_norm_density"], abs=1e-14)


def test_highlat_concentration_zero_edge_separation_and_opposite_polarity() -> None:
    # 6 stations: 3 high (LRV, THL, ABK), 3 low (ASP, KOU, HUA)
    codes = np.array(["LRV", "THL", "ABK", "ASP", "KOU", "HUA"])
    mlat = np.array([68.9, 86.8, 66.3, -30.0, 12.0, -1.0])
    n_t = 60
    time = np.arange(
        np.datetime64("2024-05-09T00", "h"),
        np.datetime64("2024-05-09T00", "h") + np.timedelta64(n_t, "h"),
        np.timedelta64(1, "h"),
    )
    rng = np.random.default_rng(7)
    dH = rng.normal(0.0, 1.0, size=(n_t, 6))
    # Around t=40 (S2): LRV & all 3 low-lat stations jump POSITIVE (+100); THL jumps NEGATIVE (-100)!
    # ABK has independent noise -> all 3 positive HL edges connect ONLY to LRV (100% on one station),
    # while THL has 3 NEGATIVE (r <= -0.7) HL edges!
    dH[40, [0, 3, 4, 5]] += 100.0
    dH[40, 1] -= 100.0

    # At t=20 (quiet): independent noise -> 0 HL edges (tests zero-edge separation)
    cache = build_hour_graph_cache(dH, mlat, list(range(12, 50)), window=12, min_common=10, threshold=0.7)
    events_df = pd.DataFrame(
        {"event_id": [1], "t_idx": [41], "time_start_utc": [pd.Timestamp("2024-05-10T17:00:00Z")]}
    )
    quiet_df = pd.DataFrame({"event_id": [1], "control_t_idx": [22]})

    ev_conc, sum_conc = compute_pre3_highlat_concentration(cache, codes, mlat, events_df, quiet_df)
    storm_row = ev_conc[ev_conc["group"] == "storm"].iloc[0]
    assert bool(storm_row["has_hl_edges"]) is True
    assert storm_row["top_high_code"] == "LRV"
    assert storm_row["max_high_share"] == pytest.approx(1.0)
    assert bool(storm_row["all_on_one_station"]) is True

    quiet_row = ev_conc[ev_conc["group"] == "quiet_control"].iloc[0]
    if not bool(quiet_row["has_hl_edges"]):
        assert np.isnan(quiet_row["max_high_share"])
        assert quiet_row["top_high_code"] == ""

    # Check S2 polarity & drop-LRV & L1O
    snap_df = pd.DataFrame(
        {
            "snapshot_id": ["S2"],
            "t_idx": [40],
            "time_start_utc": ["2024-05-10 16:00:00+00:00"],
            "time_end_utc": ["2024-05-10 17:00:00+00:00"],
            "dst_nt": [66.0],
        }
    )
    s14_df, s2_sign_df = compute_s1_s4_lrv_l1o_and_polarity(
        time, dH, dH - np.nanmean(dH, axis=1, keepdims=True), codes, mlat, snap_df
    )
    orig = s14_df[s14_df["variant"] == "original_12h_raw"].iloc[0]
    nolrv = s14_df[s14_df["variant"] == "drop_LRV_12h_raw"].iloc[0]
    l1o = s14_df[s14_df["variant"] == "l1o_11h_min9_raw"].iloc[0]

    assert int(orig["n_edges_hl_pos_t70"]) == 3
    assert int(orig["lrv_hl_pos_edges"]) == 3
    assert int(orig["n_edges_hl_neg_t70"]) == 3  # THL negatively correlated with 3 low-lat stations!
    assert int(orig["n_edges_hl_abs_t70"]) == 6
    assert int(nolrv["n_edges_hl_pos_t70"]) == 0  # dropping LRV drops positive HL edges from 3 -> 0
    assert int(l1o["n_edges_hl_pos_t70"]) == 0    # dropping single jump hour t=40 drops HL edges to 0

    high_sign = s2_sign_df[s2_sign_df["band"] == "high_abs_mlat_ge_60"].iloc[0]
    assert "LRV" in str(high_sign["positive_station_codes_if_high"])
    assert "THL" in str(high_sign["negative_station_codes_if_high"])


def test_verify_script_cross_checks_pass_on_frozen_data(tmp_path) -> None:
    """Run the additive verification script on the frozen official data (skipped if unavailable)."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if not (root.parent / "data" / "hourly_qc.npz").exists() or not (root / "results" / "events_dst50.csv").exists():
        pytest.skip("official data / frozen primary results not available")
    out = tmp_path / "si"
    proc = subprocess.run(
        [sys.executable, str(root / "scripts" / "verify_station_influence.py"), "--out", str(out),
         "--no-evidence-copy", "--n-bruteforce-hours", "5"],
        cwd=root, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    chk = pd.read_csv(out / "verify_checks.csv")
    assert (chk["status"] == "PASS").all()
    assert "S2_cross_lat_edges_all_incident_to_LRV" in set(chk["check"])
