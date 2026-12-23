"""Unit tests for stats.py: bootstrap CIs, exact sign-permutation, confounder regressions, cond residuals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from geomag_physics.stats import (
    compute_pre_vs_far_summary,
    event_bootstrap_ci,
    event_sign_permutation_pvalue,
    fit_train_conditional_residuals,
    run_confounder_control_regressions,
)


def test_exact_sign_permutation_and_bootstrap() -> None:
    # 6 strictly positive values -> exact two-sided p = 2 / 2^6 = 2/64 = 0.03125
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    p, mode = event_sign_permutation_pvalue(vals, exact_max_n=14)
    assert mode == "exact_2^6"
    assert p == pytest.approx(2.0 / 64.0)

    mean_v, med_v, lo, hi = event_bootstrap_ci(vals, n_boot=5000, seed=7)
    assert mean_v == pytest.approx(3.5)
    assert med_v == pytest.approx(3.5)
    assert lo > 1.0 and hi < 6.0 and lo < mean_v < hi


def test_confounder_regression_attenuates_purely_dst_driven_signal() -> None:
    # Build synthetic hourly table where metric M = 0.1 + (-0.01)*Dst + tiny noise (ZERO direct storm effect!)
    n_t = 1200
    rng = np.random.default_rng(2026)
    time = pd.date_range("2023-01-01", periods=n_t, freq="h", tz="UTC")
    dst = rng.normal(-5.0, 2.0, size=n_t)

    storm_centers = np.arange(100, 600, 50)  # 10 events
    ctrl_centers = np.arange(650, 1150, 50)  # 10 matched controls
    for s in storm_centers:
        dst[s - 3 : s + 1] = [-25.0, -35.0, -45.0, -60.0]

    metric = 0.10 + (-0.01) * dst + rng.normal(0.0, 0.005, size=n_t)
    hourly_df = pd.DataFrame(
        {
            "t_idx": np.arange(n_t),
            "time_start_utc": time,
            "dst": dst,
            "ddst_2h": np.r_[np.nan, np.nan, dst[2:] - dst[:-2]],
            "ddst_3h": np.r_[np.nan, np.nan, np.nan, dst[3:] - dst[:-3]],
            "ddst_6h": np.r_[np.full(6, np.nan), dst[6:] - dst[:-6]],
            "dst_12h_min": pd.Series(dst).rolling(12).min().to_numpy(),
            "bs_12h_mean": np.maximum(0.0, -dst / 10.0),
            "speed_12h_mean": np.full(n_t, 450.0) + rng.normal(0, 10, n_t),
            "pressure_12h_mean": np.full(n_t, 2.5) + rng.normal(0, 0.2, n_t),
            "ey_12h_mean": np.maximum(0.0, -dst / 15.0),
            "dh_rms_median": 5.0 + 0.2 * np.abs(dst),
            "cm_evr": 0.2 + 0.005 * np.abs(dst),
            "raw_t70_edge_density": metric,
        }
    )
    events_df = pd.DataFrame({"event_id": np.arange(1, 11), "t_idx": storm_centers})
    controls_df = pd.DataFrame(
        {"event_id": np.arange(1, 11), "control_t_idx": ctrl_centers, "matched": True}
    )

    sum_df, _ = compute_pre_vs_far_summary(
        hourly_df, events_df, controls_df, ["raw_t70_edge_density"], n_boot=1000, n_perm=1000
    )
    # Unadjusted DiD should be ~ +0.30 (since Dst drops by ~30 nT -> -0.01 * -30 = +0.30)
    assert sum_df.iloc[0]["did_mean"] == pytest.approx(0.30, abs=0.03)

    reg_df = run_confounder_control_regressions(
        hourly_df, events_df, controls_df, ["raw_t70_edge_density"]
    )
    sub = reg_df[reg_df["outcome_type"] == "pre_level"]
    b_m0 = float(sub.loc[sub["model"] == "M0_unadjusted", "beta_storm"].iloc[0])
    b_m1 = float(sub.loc[sub["model"] == "M1_dst_and_trend", "beta_storm"].iloc[0])
    # Controlling for Dst must collapse beta_storm from ~0.30 down to ~0!
    assert abs(b_m0 - 0.30) < 0.03
    assert abs(b_m1) < 0.03


def test_train_conditional_residual_model_zero_leakage() -> None:
    rng = np.random.default_rng(11)
    # 500 train hours in 2021 + 500 test hours in 2023
    t_train = pd.date_range("2021-01-01", periods=500, freq="h", tz="UTC")
    t_test = pd.date_range("2023-01-01", periods=500, freq="h", tz="UTC")
    times = t_train.append(t_test)
    n = len(times)
    dst = rng.normal(-15.0, 20.0, size=n)
    ddst_2h = rng.normal(0.0, 5.0, size=n)
    ey = np.maximum(0.0, -dst * 0.1 + rng.normal(0, 0.5, size=n))
    # True relationship: M = 0.2 - 0.004 * dst + 0.02 * ey + small noise
    y = 0.2 - 0.004 * dst + 0.02 * ey + rng.normal(0.0, 0.01, size=n)

    df = pd.DataFrame(
        {
            "t_idx": np.arange(n),
            "time_start_utc": times,
            "dst": dst,
            "ddst_2h": ddst_2h,
            "ddst_3h": ddst_2h,
            "ddst_6h": ddst_2h,
            "dst_12h_min": dst - 5.0,
            "bs_12h_mean": ey / 0.4,
            "speed_12h_mean": np.full(n, 420.0),
            "pressure_12h_mean": np.full(n, 2.0),
            "ey_12h_mean": ey,
            "raw_t70_edge_density": y,
        }
    )
    resid_df, fit_df = fit_train_conditional_residuals(
        df, ["raw_t70_edge_density"], train_end_exclusive="2022-01-01T00:00:00Z"
    )
    assert int(fit_df.iloc[0]["n_train"]) == 500
    assert int(fit_df.iloc[0]["n_test_eval"]) == 500
    assert float(fit_df.iloc[0]["test_r2"]) > 0.90
    # Out-of-sample test residuals must be tiny and near zero mean
    test_resid = resid_df["raw_t70_edge_density_cond_resid"].iloc[500:].to_numpy()
    assert abs(float(np.mean(test_resid))) < 0.01
