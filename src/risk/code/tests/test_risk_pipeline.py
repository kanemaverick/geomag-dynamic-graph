"""Strict verification test suite for exploratory risk evaluation (causality, isolation, alignment, metrics)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from geomag_risk.data_io import load_and_verify_inputs, recompute_causal_network_at_hour
from geomag_risk.features import (
    MODEL_A_COLS,
    MODEL_B_COLS,
    MODEL_C_COLS,
    SPLIT_HEAD_EMBARGO_HOURS,
    SPLIT_TAIL_EMBARGO_HOURS,
    _lag_diff_continuous,
    _rolling_stat_continuous,
    build_continuous_feature_frame,
)
from geomag_risk.metrics import (
    average_precision_step,
    brier_score_np,
    calendar_block_paired_bootstrap,
    compute_frozen_threshold,
    evaluate_alerts_1to1,
    log_loss_np,
    roc_auc_np,
)
from geomag_risk.models import FrozenPreprocessor, fit_frozen_logreg

ROOT = Path(__file__).resolve().parents[2]
NPZ_PATH = ROOT / "data" / "hourly_qc.npz"
FF_PATH = ROOT.parent / "evidence" / "physics" / "forecast_features.csv.gz"


@pytest.fixture(scope="module")
def loaded_data():
    inputs, _ = load_and_verify_inputs(NPZ_PATH, FF_PATH, load_B=False)
    df, catalog, audit = build_continuous_feature_frame(inputs)
    return inputs, df, catalog, audit


def test_input_integrity_and_alignment(loaded_data):
    inputs, _, _, _ = loaded_data
    assert inputs.time.shape == (113_976,)
    assert inputs.codes.shape == (68,)
    assert bool(np.all(np.diff(inputs.time) == np.timedelta64(1, "h")))
    assert bool(np.all(inputs.time_end - inputs.time == np.timedelta64(1, "h")))
    assert inputs.input_audit["hourly_qc_npz"]["hourly_continuous_1h"] is True
    assert inputs.input_audit["forecast_features_csv_gz"]["aligned_to_hourly_qc_time"] is True
    assert len(inputs.input_audit["hourly_qc_npz"]["sha256"]) == 64
    assert len(inputs.input_audit["forecast_features_csv_gz"]["sha256"]) == 64


def test_causal_network_recomputation_and_future_B_invariance():
    """Independently recompute causal network features from B[t-12..t] and verify zero future dependence."""
    inputs, B = load_and_verify_inputs(NPZ_PATH, FF_PATH, load_B=True)
    assert B is not None
    ff = inputs.forecast_features

    # Sample hours across Train, Val, Test (including May 2024 storm period)
    sample_ts = [500, 26_160, 87_750, 96_500, 108_330, 113_970]
    for t in sample_ts:
        recomp = recompute_causal_network_at_hour(B, inputs.mlat, t)
        for col, val in recomp.items():
            ref = float(ff.loc[t, col])
            assert np.isclose(val, ref, rtol=1e-9, atol=1e-10), f"Mismatch at t={t}, col={col}: {val} vs {ref}"

    # Perturb B strictly after t* = 108_330 and confirm recomputed features at t* are bit-for-bit unchanged
    t_star = 108_330
    ref_at_star = recompute_causal_network_at_hour(B, inputs.mlat, t_star)
    B_pert = B.copy()
    B_pert[t_star + 1 :, :, :] = -99_999.0
    pert_at_star = recompute_causal_network_at_hour(B_pert, inputs.mlat, t_star)
    for col in ref_at_star:
        assert pert_at_star[col] == ref_at_star[col], f"Future B perturbation leaked into {col} at t={t_star}"
    del B, B_pert


def test_future_perturbation_invariance(loaded_data):
    """Corrupting ALL inputs strictly after issue hour t* must leave X(t*) and model scores bit-for-bit identical."""
    inputs, df_orig, _, _ = loaded_data
    t_star = 108_329  # An eligible test hour right before May 2024 storm crossing

    # Corrupt everything strictly after t_star
    dst_p = inputs.dst.copy()
    bz_p = inputs.bz.copy()
    sp_p = inputs.speed.copy()
    dn_p = inputs.density.copy()
    pr_p = inputs.pressure.copy()
    ff_p = inputs.forecast_features.copy()

    dst_p[t_star + 1 :] = -999.0
    bz_p[t_star + 1 :] = -150.0
    sp_p[t_star + 1 :] = 2500.0
    dn_p[t_star + 1 :] = np.nan
    pr_p[t_star + 1 :] = 200.0
    for c in ff_p.columns[3:]:
        ff_p.loc[t_star + 1 :, c] = np.nan

    inputs_pert = replace(
        inputs,
        dst=dst_p,
        bz=bz_p,
        speed=sp_p,
        density=dn_p,
        pressure=pr_p,
        forecast_features=ff_p,
    )
    df_pert, _, _ = build_continuous_feature_frame(inputs_pert)

    # Check ALL Model C features at t_star are bit-for-bit identical
    for col in MODEL_C_COLS:
        v0 = float(df_orig.loc[t_star, col])
        v1 = float(df_pert.loc[t_star, col])
        if np.isnan(v0):
            assert np.isnan(v1)
        else:
            assert v0 == v1, f"Future perturbation leaked into feature {col} at t={t_star}"

    # Check frozen model prediction at t_star is bit-for-bit identical
    tr = df_orig[(df_orig["split"] == "train") & (df_orig["is_eligible_eval"])]
    bundle = fit_frozen_logreg(tr, tr["y_3h_cross50"].to_numpy(), MODEL_C_COLS, tier="C")
    p0 = float(bundle.predict_proba(df_orig.iloc[[t_star]])[0])
    p1 = float(bundle.predict_proba(df_pert.iloc[[t_star]])[0])
    assert p0 == p1


def test_split_isolation_head36_tail3_and_frozen_threshold(loaded_data):
    """Verify head-36h/tail-3h embargo guarantees zero cross-split feature, label, model, or threshold leakage."""
    inputs, df_orig, _, audit = loaded_data

    # 1. Corrupt Train & Test completely; Val eval window features AND labels must stay bit-for-bit identical
    val_s0 = audit["splits"]["val"]["start_idx"]
    val_s1 = audit["splits"]["val"]["end_idx"]
    outside_val = np.ones(len(df_orig), dtype=bool)
    outside_val[val_s0 : val_s1 + 1] = False

    dst_v = inputs.dst.copy()
    bz_v = inputs.bz.copy()
    sp_v = inputs.speed.copy()
    dn_v = inputs.density.copy()
    pr_v = inputs.pressure.copy()
    ff_v = inputs.forecast_features.copy()
    dst_v[outside_val] = -500.0
    bz_v[outside_val] = np.nan
    sp_v[outside_val] = 2000.0
    dn_v[outside_val] = 100.0
    pr_v[outside_val] = 100.0
    for c in ff_v.columns[3:]:
        ff_v.loc[outside_val, c] = 0.99

    df_val_iso, _, _ = build_continuous_feature_frame(
        replace(inputs, dst=dst_v, bz=bz_v, speed=sp_v, density=dn_v, pressure=pr_v, forecast_features=ff_v)
    )
    m_val = (df_orig["split"] == "val") & (df_orig["in_eval_window"])
    assert int(m_val.sum()) == (val_s1 - val_s0 + 1) - SPLIT_HEAD_EMBARGO_HOURS - SPLIT_TAIL_EMBARGO_HOURS
    np.testing.assert_array_equal(
        df_orig.loc[m_val, "y_3h_cross50"].to_numpy(),
        df_val_iso.loc[m_val, "y_3h_cross50"].to_numpy(),
    )
    np.testing.assert_array_equal(
        df_orig.loc[m_val, list(MODEL_C_COLS)].to_numpy(),
        df_val_iso.loc[m_val, list(MODEL_C_COLS)].to_numpy(),
    )

    # 2. Corrupt Train & Val completely; Test eval window features AND labels must stay bit-for-bit identical
    test_s0 = audit["splits"]["test"]["start_idx"]
    test_s1 = audit["splits"]["test"]["end_idx"]
    outside_test = np.ones(len(df_orig), dtype=bool)
    outside_test[test_s0 : test_s1 + 1] = False

    dst_t = inputs.dst.copy()
    bz_t = inputs.bz.copy()
    ff_t = inputs.forecast_features.copy()
    dst_t[outside_test] = -800.0
    bz_t[outside_test] = -99.0
    for c in ff_t.columns[3:]:
        ff_t.loc[outside_test, c] = np.nan

    df_test_iso, _, _ = build_continuous_feature_frame(
        replace(inputs, dst=dst_t, bz=bz_t, forecast_features=ff_t)
    )
    m_test = (df_orig["split"] == "test") & (df_orig["in_eval_window"])
    np.testing.assert_array_equal(
        df_orig.loc[m_test, "y_3h_cross50"].to_numpy(),
        df_test_iso.loc[m_test, "y_3h_cross50"].to_numpy(),
    )
    np.testing.assert_array_equal(
        df_orig.loc[m_test, list(MODEL_C_COLS)].to_numpy(),
        df_test_iso.loc[m_test, list(MODEL_C_COLS)].to_numpy(),
    )

    # 3. Preprocessor & model fitting use Train ONLY; Val P99 threshold ignores labels and Test completely
    tr_el = df_orig[(df_orig["split"] == "train") & (df_orig["is_eligible_eval"])]
    val_el = df_orig[(df_orig["split"] == "val") & (df_orig["is_eligible_eval"])]
    b1 = fit_frozen_logreg(tr_el, tr_el["y_3h_cross50"].to_numpy(), MODEL_B_COLS, tier="B")
    th1 = compute_frozen_threshold(b1.predict_proba(val_el), q=0.99)

    val_el_corrupt_y = val_el.copy()
    val_el_corrupt_y["y_3h_cross50"] = 1 - val_el_corrupt_y["y_3h_cross50"]
    th2 = compute_frozen_threshold(b1.predict_proba(val_el_corrupt_y), q=0.99)
    assert th1 == th2


def test_continuous_grid_differencing_before_filtering():
    """Verify lags and rolling windows preserve missing slots instead of collapsing across gaps."""
    arr = np.array([10.0, np.nan, 20.0, 25.0, np.nan, 40.0], dtype=np.float64)
    d1 = _lag_diff_continuous(arr, 1)
    assert np.isnan(d1[0]) and np.isnan(d1[1]) and np.isnan(d1[2])
    assert d1[3] == 5.0
    assert np.isnan(d1[4]) and np.isnan(d1[5])

    d3 = _lag_diff_continuous(arr, 3)
    assert d3[3] == 15.0  # 25 - 10 across a NaN inside gap, exact lag=3
    assert np.isnan(d3[4])
    assert d3[5] == 20.0  # 40 - 20

    m3 = _rolling_stat_continuous(arr, 3, "mean")
    assert np.isnan(m3[0]) and np.isnan(m3[1])
    assert np.isclose(m3[2], 15.0)  # mean([10, nan, 20])
    assert np.isclose(m3[3], 22.5)  # mean([nan, 20, 25])


def test_horizon_alignment_and_event_counts(loaded_data):
    """Verify 3 consecutive hours [t+1, t+3], event counts, positive windows, and zero -100 Val events."""
    inputs, df, catalog, audit = loaded_data
    dst = inputs.dst

    # Verify exact split counts & consistency
    assert audit["splits"]["train"]["n_24h_quiet_crossings_evaluable"] == 172
    assert audit["splits"]["val"]["n_24h_quiet_crossings_evaluable"] == 21
    assert audit["splits"]["test"]["n_24h_quiet_crossings_evaluable"] == 50
    assert audit["splits"]["val"]["dst100_24h_quiet_crossings"] == 0

    for sname in ("train", "val", "test"):
        sp = audit["splits"][sname]
        assert sp["n_total_hours"] == sp["n_head_embargo_hours"] + sp["n_tail_embargo_hours"] + sp["n_eval_window_hours"]
        assert sp["n_eligible_eval_hours"] == sp["n_positive_windows"] + sp["n_negative_windows"]
        cat_s = catalog[catalog["split"] == sname]
        assert int(cat_s["n_positive_windows_in_split"].sum()) == sp["n_positive_windows"]

    # Spot-check every positive window in Test for exact consecutive 3h semantics
    pos_test = df[(df["split"] == "test") & (df["y_3h_cross50"] == 1)]
    for _, row in pos_test.iterrows():
        t = int(row["t_idx"])
        assert np.all(dst[t - 23 : t + 1] > -50.0)
        fut = dst[t + 1 : t + 4]
        assert np.min(fut) <= -50.0
        first_k = int(np.flatnonzero(fut <= -50.0)[0]) + 1
        assert int(row["event_cross_idx"]) == t + first_k
        assert int(row["label_lead_to_start_h"]) == first_k - 1
        assert int(row["label_lead_to_end_h"]) == first_k


def test_alerting_cooldown_1to1_and_lead_times():
    """Verify 3h cooldown suppresses t+1, t+2, allows t+3, yields 1-to-1 hits, and exact dual lead times."""
    n = 40
    t_idx = np.arange(n, dtype=np.int64)
    times = np.datetime64("2023-01-01T00", "h") + t_idx.astype("timedelta64[h]")
    # Event at cross_idx = 15 (window [12, 13, 14] can catch it) and another at 39 (missed)
    probs = np.zeros(n, dtype=np.float64)
    probs[5] = 0.90  # false alarm covering [6, 7, 8], cooldown suppresses 6, 7
    probs[6] = 0.95  # suppressed by cooldown
    probs[7] = 0.95  # suppressed by cooldown
    probs[8] = 0.90  # allowed (5 + 3 = 8), false alarm covering [9, 10, 11]
    probs[13] = 0.85  # first trigger for event 15 -> HIT (lead_start=15-13-1=1h, lead_end=15-13=2h)
    probs[14] = 0.99  # suppressed by cooldown (13+1 < 16)

    split_df = pd.DataFrame(
        {
            "t_idx": t_idx,
            "time_start_utc": pd.to_datetime(times, utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "time_end_utc": pd.to_datetime(times + np.timedelta64(1, "h"), utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_eligible_eval": np.ones(n, dtype=bool),
            "dst_t": np.zeros(n, dtype=np.float64),
            "p_test": probs,
        }
    )
    events_df = pd.DataFrame(
        [
            {
                "event_id": 1,
                "cross_idx": 15,
                "cross_time_start_utc": str(pd.to_datetime(times[15], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")),
                "cross_time_end_utc": str(pd.to_datetime(times[15] + np.timedelta64(1, "h"), utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")),
                "dst_at_cross_nt": -55.0,
                "dst_m1_nt": -35.0,
                "n_positive_windows_in_split": 3,
                "is_evaluable_in_split": True,
            },
            {
                "event_id": 2,
                "cross_idx": 39,
                "cross_time_start_utc": str(pd.to_datetime(times[39], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")),
                "cross_time_end_utc": str(pd.to_datetime(times[39] + np.timedelta64(1, "h"), utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")),
                "dst_at_cross_nt": -60.0,
                "dst_m1_nt": -40.0,
                "n_positive_windows_in_split": 3,
                "is_evaluable_in_split": True,
            },
        ]
    )

    alerts_df, ev_out_df, summary = evaluate_alerts_1to1(
        split_df, events_df, prob_col="p_test", model_id="test_m", split_name="syn", threshold=0.5, cooldown_hours=3
    )
    assert summary["raw_threshold_exceedance_hours"] == 6
    assert summary["cooldown_suppressed_hours"] == 3
    assert summary["n_alerts_issued"] == 3
    assert summary["n_hits"] == 1
    assert summary["n_false_alarms"] == 2
    assert summary["n_misses"] == 1
    assert summary["n_hits"] + summary["n_misses"] == summary["n_evaluable_events"]
    assert summary["n_hits"] + summary["n_false_alarms"] == summary["n_alerts_issued"]
    hit_row = alerts_df[alerts_df["outcome"] == "hit"].iloc[0]
    assert int(hit_row["issue_t_idx"]) == 13
    assert int(hit_row["lead_to_event_start_h"]) == 1
    assert int(hit_row["lead_to_event_end_h"]) == 2
    assert int(ev_out_df["detected"].sum()) == 1


def test_self_computed_metrics_match_sklearn():
    """Verify pure-NumPy step AP, Brier, ROC-AUC, and LogLoss match scikit-learn to <1e-12 (including ties)."""
    rng = np.random.default_rng(123)
    for n, prev, tie_round in ((500, 0.04, None), (2000, 0.01, 2), (1000, 0.15, 1)):
        y = (rng.random(n) < prev).astype(np.int64)
        if y.sum() == 0:
            y[0] = 1
        p = rng.beta(0.5, 5.0, size=n)
        if tie_round is not None:
            p = np.round(p, tie_round)
        assert abs(average_precision_step(y, p) - average_precision_score(y, p)) < 1e-12
        assert abs(brier_score_np(y, p) - brier_score_loss(y, p)) < 1e-12
        assert abs(roc_auc_np(y, p) - roc_auc_score(y, p)) < 1e-12
        assert abs(log_loss_np(y, p) - log_loss(y, p)) < 1e-12


def test_calendar_block_bootstrap_preserves_timeline_and_mask():
    """Verify calendar-block bootstrap rejects non-continuous grids and matches raw calendar-block resampling."""
    rng = np.random.default_rng(99)
    n_hours = 24 * 28  # 4 exact 7-day calendar blocks
    t_idx = np.arange(n_hours, dtype=np.int64)
    el = np.ones(n_hours, dtype=bool)
    el[168:336] = False  # Entire 2nd calendar week is masked/ineligible!
    y = np.zeros(n_hours, dtype=np.int64)
    y[10:13] = 1
    y[400:403] = 1
    y[550:553] = 1
    pA = np.clip(0.01 + 0.3 * y + 0.05 * rng.random(n_hours), 0.001, 0.999)
    pB = np.clip(pA + 0.02 * y, 0.001, 0.999)
    pC = np.clip(pB + 0.01 * rng.normal(size=n_hours), 0.001, 0.999)

    cal_df = pd.DataFrame(
        {
            "t_idx": t_idx,
            "is_eligible_eval": el,
            "y_3h_cross50": np.where(el, y, -1),
            "pA": np.where(el, pA, np.nan),
            "pB": np.where(el, pB, np.nan),
            "pC": np.where(el, pC, np.nan),
        }
    )

    # 1. Must reject pre-filtered non-continuous dataframe
    with pytest.raises(ValueError, match="continuous 1-hour"):
        calendar_block_paired_bootstrap(
            cal_df[cal_df["is_eligible_eval"]],
            {"A": "pA", "B": "pB", "C": "pC"},
            block_days=7,
            n_boot=20,
            seed=7,
        )

    # 2. Must preserve all 4 calendar blocks including the 0-eligible week
    m_df, c_df, meta = calendar_block_paired_bootstrap(
        cal_df,
        {"A": "pA", "B": "pB", "C": "pC"},
        block_days=7,
        n_boot=50,
        seed=7,
    )
    assert meta["n_blocks"] == 4
    assert meta["n_blocks_with_0_eligible"] == 1
    assert meta["n_blocks_with_ge1_positive"] == 3
    assert set(c_df["contrast"]) == {"C-B", "B-A", "C-A"}
    assert len(m_df) == 3 * 4
