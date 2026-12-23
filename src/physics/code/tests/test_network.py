"""Unit tests for network.py: exact pairwise Pearson r, zero-var, dynamic denominators, MLT, lags."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import pearsonr

from geomag_physics.network import (
    compute_directed_lag_table,
    compute_hourly_topology_table,
    compute_lagged_cross_correlation,
    compute_topology_from_corr,
    compute_window_correlation,
    compute_window_correlation_leave_one_peak_out,
)


def test_window_correlation_matches_naive_pearsonr_with_nans_and_zerovar() -> None:
    rng = np.random.default_rng(123)
    W = rng.normal(100.0, 15.0, size=(12, 8))
    # Station 1: constant (zero variance -> must be inactive)
    W[:, 1] = 42.0
    # Station 2: 3 NaNs (only 9 valid -> must be inactive for min_common=10)
    W[[0, 3, 7], 2] = np.nan
    # Station 3 & 4: each has 2 NaNs at non-overlapping indices -> 10 valid each, but only 8 common!
    W[[0, 1], 3] = np.nan
    W[[2, 3], 4] = np.nan
    # Station 5: 1 NaN -> 11 valid, shares 10 common with station 3 (missing 0,1 vs missing 5)
    W[5, 5] = np.nan
    # Station 6: constant on the 10 common indices with station 3, non-constant overall!
    W[:, 6] = 5.0
    W[0, 6] = 99.0  # non-constant overall, but index 0 is NaN in station 3!

    wres = compute_window_correlation(W, min_common=10)
    # Station 1 (zero var) and station 2 (9 valid) must NOT be active
    assert 1 not in wres.active_idx
    assert 2 not in wres.active_idx
    assert set(wres.active_idx.tolist()) == {0, 3, 4, 5, 6, 7}

    pos = {orig: i for i, orig in enumerate(wres.active_idx.tolist())}
    # Pair (3, 4) has only 8 common valid -> must be invalid pair
    assert not wres.valid_pair[pos[3], pos[4]]
    assert np.isnan(wres.corr[pos[3], pos[4]])
    # Pair (3, 6): on common indices (2..11), station 6 is constant 5.0 -> must be invalid pair!
    assert not wres.valid_pair[pos[3], pos[6]]
    assert np.isnan(wres.corr[pos[3], pos[6]])

    # Verify every active pair against naive scipy.stats.pearsonr
    for i_orig in wres.active_idx:
        for j_orig in wres.active_idx:
            if i_orig >= j_orig:
                continue
            ii, jj = pos[int(i_orig)], pos[int(j_orig)]
            m = np.isfinite(W[:, i_orig]) & np.isfinite(W[:, j_orig])
            if m.sum() >= 10 and np.var(W[m, i_orig]) > 1e-12 and np.var(W[m, j_orig]) > 1e-12:
                expected_r, _ = pearsonr(W[m, i_orig], W[m, j_orig])
                assert wres.valid_pair[ii, jj]
                assert wres.corr[ii, jj] == pytest.approx(expected_r, abs=1e-12)
            else:
                assert not wres.valid_pair[ii, jj]
                assert np.isnan(wres.corr[ii, jj])


def test_topology_exact_graph_metrics_and_dynamic_denominators() -> None:
    # Construct 6 stations: 3 high-lat (|mlat|>=60), 3 low-lat (|mlat|<40)
    mlat = np.array([70.0, 65.0, -68.0, 20.0, -15.0, 10.0])
    # High stations (0,1,2) form a triangle with r=0.95; low stations (3,4) connected (r=0.9);
    # station 5 isolated; cross-lat edge (0, 3) has r=0.85.
    # Total edges = 3 (HH) + 1 (LL) + 1 (HL) = 5 edges.
    t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    s_high = np.sin(t)
    s_low = np.cos(t)
    s_iso = np.sin(3 * t)
    # Build signals with controlled correlations
    W = np.column_stack(
        [
            s_high + 0.5 * s_low,  # 0: correlates with high and low (0,3)
            s_high,                # 1
            s_high * 1.1,          # 2
            s_low + 0.5 * s_high,  # 3
            s_low,                 # 4
            s_iso,                 # 5
        ]
    )
    wres = compute_window_correlation(W, min_common=10)
    # Verify exact correlations first
    topo = compute_topology_from_corr(
        wres, mlat=mlat, threshold=0.7, mlt_hours=np.array([22.0, 23.0, 1.0, 10.0, 11.0, 12.0])
    )
    assert topo["n_active"] == 6
    assert topo["n_possible_edges"] == 15
    assert topo["n_possible_hl"] == 9
    assert topo["n_night_high"] == 3
    assert topo["n_possible_night_high"] == 3
    # High stations (0,1,2) are all nightside and mutually correlated >= 0.7 -> density = 1.0
    assert topo["nightside_high_density"] == pytest.approx(1.0)
    assert np.isnan(topo["dayside_high_density"])  # 0 dayside high-lat stations -> NaN!
    assert topo["n_edges"] >= 5
    assert topo["edge_density"] == pytest.approx(topo["n_edges"] / 15.0)
    assert topo["mean_degree"] == pytest.approx(2.0 * topo["n_edges"] / 6.0)
    assert topo["cross_lat_norm_density"] == pytest.approx(topo["n_edges_hl"] / 9.0)
    assert topo["cross_lat_edge_frac"] == pytest.approx(topo["n_edges_hl"] / topo["n_edges"])


def test_causal_12diff_window_alignment_and_lag_asymmetry() -> None:
    n_t, n_s = 40, 4
    time = np.arange(
        np.datetime64("2023-05-01T00", "h"),
        np.datetime64("2023-05-01T00", "h") + np.timedelta64(n_t, "h"),
        np.timedelta64(1, "h"),
    )
    mlat = np.array([70.0, 68.0, 15.0, 20.0])  # 2 high, 2 low
    rng = np.random.default_rng(99)
    # High stations lead Low stations by exactly 1 hour!
    driver = rng.normal(0.0, 10.0, size=n_t)
    dH = np.zeros((n_t, n_s), dtype=np.float64)
    dH[0, :] = np.nan
    dH[1:, 0] = driver[1:]
    dH[1:, 1] = driver[1:] + rng.normal(0, 0.2, size=n_t - 1)
    dH[2:, 2] = driver[1:-1] + rng.normal(0, 0.2, size=n_t - 2)
    dH[2:, 3] = driver[1:-1] + rng.normal(0, 0.2, size=n_t - 2)
    dH[1, 2:] = np.nan

    # Check exact timestamp start/end labeling and t < 12 NaN behavior
    topo_df = compute_hourly_topology_table(
        time, dH, mlat, t_indices=[5, 11, 12, 25], thresholds=(0.7,)
    )
    assert np.isnan(topo_df.loc[topo_df["t_idx"] == 5, "t70_edge_density"].iloc[0])
    assert np.isnan(topo_df.loc[topo_df["t_idx"] == 11, "t70_edge_density"].iloc[0])
    assert np.isfinite(topo_df.loc[topo_df["t_idx"] == 12, "t70_edge_density"].iloc[0])
    row25 = topo_df.loc[topo_df["t_idx"] == 25].iloc[0]
    assert row25["time_end_utc"] - row25["time_start_utc"] == np.timedelta64(1, "h")

    # Check 1-hour lag asymmetry: High leads Low -> asym_mean_r > 0
    lag_df = compute_directed_lag_table(time, dH, mlat, t_indices=[25, 30], lags=(1, 2))
    assert lag_df["lag1_mean_r_h2l"].iloc[0] > 0.95
    assert lag_df["lag1_asym_mean_r"].iloc[0] > 0.5

    # Verify lagged correlation against scipy directly
    corr_lag, valid_lag = compute_lagged_cross_correlation(dH[13:25], dH[14:26], min_common=10)
    r_exp, _ = pearsonr(dH[13:25, 0], dH[14:26, 2])
    assert valid_lag[0, 2]
    assert corr_lag[0, 2] == pytest.approx(r_exp, abs=1e-12)


def test_leave_one_peak_hour_out_removes_single_jump_leverage() -> None:
    rng = np.random.default_rng(77)
    # 11 hours of independent noise across 6 stations + 1 massive global SSC jump at hour 6!
    W = rng.normal(0.0, 2.0, size=(12, 6))
    W[6, :] += 200.0  # single global jump makes raw correlation ~ 0.999 across all stations!

    mlat = np.array([70.0, 65.0, 62.0, 20.0, 15.0, 10.0])
    orig_wres = compute_window_correlation(W, min_common=10)
    orig_topo = compute_topology_from_corr(orig_wres, mlat=mlat, threshold=0.7)
    assert orig_topo["edge_density"] > 0.95

    l1o_wres, drop_s, drop_med = compute_window_correlation_leave_one_peak_out(W, min_common=9)
    l1o_topo = compute_topology_from_corr(l1o_wres, mlat=mlat, threshold=0.7)
    assert drop_s == 6
    assert drop_med > 150.0
    # After removing the single global jump hour, independent noise has near-zero edge density!
    assert l1o_topo["edge_density"] < 0.20
