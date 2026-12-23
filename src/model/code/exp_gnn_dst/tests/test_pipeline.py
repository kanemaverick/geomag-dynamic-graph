"""Comprehensive shape, causality, graph-control, pooling, bootstrap, and event-warning unit tests.

NOTE: Synthetic arrays here are strictly for structural/mathematical unit testing ONLY.
No scientific or empirical conclusions are ever drawn from synthetic data.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.config import ExperimentConfig
from src.dataset import (
    GeomagWindowDataset,
    build_batch_adjacency,
    compute_dynamic_corr_adj_batch,
    load_hourly_npz,
    permute_adj_only,
    prepare_dataset,
)
from src.evaluate import (
    compute_metrics,
    evaluate_event_warnings,
    evaluate_may2024_storm,
    paired_block_bootstrap,
)
from src.models import OBrienMcPherron2000Model, StationGNN, count_parameters
from src.train import (
    ALL_MODEL_NAMES,
    GNN_MODES,
    configure_resources,
    evaluate_swap_graph_sensitivity,
    set_all_seeds,
    train_single_model,
)


def _make_synthetic_raw(T: int = 900, N: int = 8, seed: int = 7):
    rng = np.random.default_rng(seed)
    t0 = np.datetime64("2024-04-20T00", "h")
    time_h = t0 + np.arange(T).astype("timedelta64[h]")
    codes = np.array([f"ST{i:02d}" for i in range(N)], dtype="<U4")
    lat = np.linspace(-40.0, 60.0, N).astype(np.float32)
    lon = np.linspace(-150.0, 150.0, N).astype(np.float32)
    mlat = lat * 0.9
    mlon = lon

    # Realistic ~40,000 nT background + correlated fluctuations
    common = np.cumsum(rng.normal(0, 6.0, size=(T, 1)), axis=0)
    B = np.zeros((T, N, 3), dtype=np.float64)
    for i in range(N):
        B[:, i, 0] = 35000.0 + 1000.0 * i + (1.0 if i < N // 2 else 0.2) * common[:, 0] + rng.normal(0, 4.0, size=T)
        B[:, i, 1] = 2000.0 + rng.normal(0, 3.0, size=T)
        B[:, i, 2] = 25000.0 + rng.normal(0, 5.0, size=T)

    # Inject NaNs in station magnetic data and solar wind
    B[120:135, 1, :] = np.nan
    B[300:305, 3, 0] = np.nan

    dst = (-15.0 + 0.4 * common[:, 0] + rng.normal(0, 5.0, size=T)).astype(np.float32)
    # Inject a sharp storm in May 2024 when timeline is long enough
    if T > 510:
        dst[500:506] = np.array([-30.0, -65.0, -110.0, -180.0, -140.0, -90.0], dtype=np.float32)
    dst[220] = np.nan  # Missing Dst hour (must NOT be dropped before shifting!)

    bz = rng.normal(0.0, 4.0, size=T).astype(np.float32)
    speed = np.clip(420.0 + rng.normal(0.0, 80.0, size=T), 250.0, 1000.0).astype(np.float32)
    density = np.clip(6.0 + rng.normal(0.0, 3.0, size=T), 0.5, 50.0).astype(np.float32)
    pressure = (1.6726e-6 * density * speed * speed).astype(np.float32)
    bz[150:154] = np.nan

    raw = {
        "time": time_h,
        "codes": codes,
        "lat": lat,
        "lon": lon,
        "mlat": mlat,
        "mlon": mlon,
        "B": B.astype(np.float32),
        "dst": dst,
        "bz": bz,
        "speed": speed,
        "density": density,
        "pressure": pressure,
    }
    return raw, {"mlat_method": "unit_test_dipole"}


def test_npz_atomic_roundtrip_and_no_shift_on_nan(tmp_path):
    raw, _ = _make_synthetic_raw(T=400, N=6)
    p = tmp_path / "hourly.npz"
    np.savez(p, **raw, mlat_method=np.array("centered_dipole"))
    loaded, meta = load_hourly_npz(p)
    assert meta["mlat_method"] == "centered_dipole"
    assert len(loaded["time"]) == 400

    cfg = ExperimentConfig(baseline_window=24, epochs=1)
    data = prepare_dataset(loaded, meta, cfg)
    # Index 220 has NaN Dst; therefore neither t=220 nor t=219,218,217 can be in any split!
    all_idx = np.concatenate([data.split_indices["train"], data.split_indices["val"], data.split_indices["test"]])
    for forbidden in (217, 218, 219, 220):
        assert forbidden not in set(all_idx.tolist())


def test_strict_causality_perturbation():
    raw, meta = _make_synthetic_raw(T=600, N=6)
    cfg = ExperimentConfig(baseline_window=24, history_hours=12)
    data1 = prepare_dataset(raw, meta, cfg)

    t_probe = int(data1.split_indices["val"][10])
    raw2 = {k: v.copy() for k, v in raw.items()}
    raw2["B"][t_probe + 1 :] += 50000.0
    raw2["dst"][t_probe + 1 :] = -999.0
    raw2["bz"][t_probe + 1 :] = -400.0
    raw2["speed"][t_probe + 1 :] = 2000.0
    data2 = prepare_dataset(raw2, meta, cfg)

    s0, s1 = t_probe - cfg.history_hours + 1, t_probe + 1
    np.testing.assert_allclose(data1.node_features[s0:s1], data2.node_features[s0:s1], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(data1.global_features[s0:s1], data2.global_features[s0:s1], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        np.nan_to_num(data1.dh_series[s0:s1], nan=-999.0),
        np.nan_to_num(data2.dh_series[s0:s1], nan=-999.0),
        atol=0.0,
        rtol=0.0,
    )


def test_dynamic_graph_properties_and_papt_invariance():
    # 12 dH steps from 13 points, overlap >= 10, r >= 0.7 hard positive weight
    torch.manual_seed(0)
    B, L, N = 8, 12, 7
    base = torch.randn(B, L, 1)
    hw = torch.cat([base + 0.05 * torch.randn(B, L, 4), torch.randn(B, L, 3)], dim=-1)
    hw[0, :5, 6] = float("nan")  # Node 6 has only 7 valid steps (< 10) -> must be masked out!

    adj, valid = compute_dynamic_corr_adj_batch(
        hw, min_overlap=10, corr_threshold=0.7, threshold_mode="hard", corr_power=1.0
    )
    assert valid[0, 6].item() == 0.0
    assert torch.all(adj[0, 6, :] == 0.0) and torch.all(adj[0, :, 6] == 0.0)
    assert torch.all(torch.isfinite(adj))
    assert torch.all(adj >= 0.0)
    # Correlated nodes 0..3 should have edges >= 0.7
    assert adj[0, 0, 1].item() >= 0.7

    # Exact P A P^T spectral preservation
    idx = torch.arange(B)
    adj_perm = permute_adj_only(adj, valid, idx, seed=42)
    eig_obs = torch.linalg.eigvalsh(adj)
    eig_perm = torch.linalg.eigvalsh(adj_perm)
    assert torch.max(torch.abs(eig_obs - eig_perm)).item() < 1e-5
    # Must actually change adjacency when nodes have distinct edge structure
    assert torch.max(torch.abs(adj - adj_perm)).item() > 0.1


def test_matched_params_and_nondegenerate_graph_sensitivity():
    raw, meta = _make_synthetic_raw(T=500, N=6)
    cfg = ExperimentConfig(baseline_window=24, hidden_dim=16, global_dim=12, epochs=2, batch_size=32)
    data = prepare_dataset(raw, meta, cfg)
    node_dim = data.node_features.shape[-1]
    glob_dim = data.global_features.shape[-1]

    # Exact same parameter count & bit-identical initial weights across all 4 GNN variants
    models = []
    for _ in GNN_MODES:
        set_all_seeds(42)
        models.append(StationGNN(node_dim, glob_dim, cfg))
    counts = [count_parameters(m) for m in models]
    assert len(set(counts)) == 1
    for p0, p1 in zip(models[0].parameters(), models[1].parameters()):
        assert torch.equal(p0, p1)

    # Verify non-degenerate sensitivity to swapping A on identical inputs
    ds = GeomagWindowDataset(data, "val", cfg)
    items = [ds[i] for i in range(16)]
    x_node = torch.stack([b["x_node"] for b in items])
    x_glob = torch.stack([b["x_glob"] for b in items])
    h_win = torch.stack([b["h_win"] for b in items])
    dst_t = torch.stack([b["dst_t"] for b in items])
    dst_dh = torch.stack([b["dst_delta_hist"] for b in items])
    t_idx = torch.stack([b["t_idx"] for b in items])
    sgeo = torch.from_numpy(data.static_geo_adj)

    a_id, m = build_batch_adjacency("identity", h_win, sgeo, t_idx, cfg)
    a_geo, _ = build_batch_adjacency("static_geo", h_win, sgeo, t_idx, cfg)
    a_obs, _ = build_batch_adjacency("dynamic_obs", h_win, sgeo, t_idx, cfg)

    models[0].eval()
    with torch.no_grad():
        y_id = models[0](x_node, x_glob, a_id, m, dst_t, dst_dh)
        y_geo = models[0](x_node, x_glob, a_geo, m, dst_t, dst_dh)
        y_obs = models[0](x_node, x_glob, a_obs, m, dst_t, dst_dh)

    assert torch.max(torch.abs(y_geo - y_id)).item() > 1e-4
    assert torch.max(torch.abs(y_obs - y_id)).item() > 1e-4


def test_end_to_end_all_models_and_evaluation_suite():
    configure_resources(2)
    raw, meta = _make_synthetic_raw(T=750, N=6)
    cfg = ExperimentConfig(baseline_window=24, hidden_dim=16, global_dim=12, epochs=2, batch_size=64)
    data = prepare_dataset(raw, meta, cfg)
    device = torch.device("cpu")

    test_idx = data.split_indices["test"]
    test_y = data.dst[test_idx[:, None] + np.array([1, 2, 3])[None, :]]
    pers_pred = np.repeat(data.dst[test_idx][:, None], 3, axis=1)

    preds = {}
    obs_state = None
    for m in ALL_MODEL_NAMES:
        res = train_single_model(m, data, cfg, seed=42, device=device, eval_test=True, keep_state_dict=(m == "gnn_dynamic_obs"))
        assert res.test_pred is not None and res.test_pred.shape == test_y.shape
        assert np.all(np.isfinite(res.test_pred))
        preds[m] = res.test_pred
        metrics = compute_metrics(res.test_pred, test_y, pers_pred)
        assert np.isfinite(metrics["rmse_mean3"])
        if m == "gnn_dynamic_obs":
            obs_state = res.state_dict

    # Swap-graph sensitivity on trained model
    swap = evaluate_swap_graph_sensitivity(obs_state, data, "test", cfg, seed=42, device=device)
    assert swap["identity"]["max_abs_diff_vs_obs_nT"] > 1e-4

    # Paired contiguous block bootstrap on 3-horizon mean RMSE
    boot = paired_block_bootstrap(preds["gnn_dynamic_obs"], preds["persistence"], test_y, block_len=12, n_boot=200)
    assert "mean3" in boot
    assert boot["mean3"]["delta_ci95_lo"] <= boot["mean3"]["delta_rmse"] <= boot["mean3"]["delta_ci95_hi"]


def test_event_warning_first_crossing_and_dedup():
    # Build an exact timeline with 2 isolated -50 nT first-crossing events at t=50 and t=110
    T = 160
    t0 = np.datetime64("2024-01-01T00", "h")
    full_time = t0 + np.arange(T).astype("timedelta64[h]")
    full_dst = np.full(T, -10.0, dtype=np.float32)
    # Event 1: first crossing at t=50 (-55 nT), minimum later at t=54 (-120 nT)
    full_dst[50:58] = np.array([-55, -70, -90, -110, -120, -95, -60, -40], dtype=np.float32)
    # Re-crossing at t=60 within 24h of t=56 -> MUST NOT count as new event!
    full_dst[60:62] = np.array([-55, -52], dtype=np.float32)
    # Event 2: isolated after >24h quiet, first crossing at t=110 (-60 nT)
    full_dst[110:114] = np.array([-60, -80, -65, -30], dtype=np.float32)

    issue_idx = np.arange(30, 150, dtype=np.int64)
    # Construct predictions:
    # - For Event 1 (t_e=50): alert at t=48 (2h lead) and t=49 (1h lead) -> 1 Hit with lead=2h!
    # - For Event 2 (t_e=110): NO alert -> 1 Miss!
    # - Duplicate false alarms at t=80, 81, 82 (within 24h) -> merged into ONLY 1 False Alarm!
    pred = np.full((len(issue_idx), 3), -10.0, dtype=np.float32)
    pos = {int(t): k for k, t in enumerate(issue_idx)}
    pred[pos[48]] = np.array([-30.0, -52.0, -70.0])  # hits t=50 with 2h lead in pre_upto_3h
    pred[pos[49]] = np.array([-58.0, -75.0, -90.0])  # hits t=50 with 1h lead in pre_1h
    pred[pos[80]] = np.array([-55.0, -60.0, -65.0])  # false alarm cluster (merged into 1)
    pred[pos[81]] = np.array([-52.0, -55.0, -60.0])
    pred[pos[82]] = np.array([-51.0, -53.0, -55.0])

    w3 = evaluate_event_warnings(full_time, full_dst, issue_idx, pred, threshold=-50.0, mode="pre_upto_3h")
    assert w3["n_events"] == 2
    assert w3["hits"] == 1
    assert w3["misses"] == 1
    assert w3["false_alarms"] == 1
    assert w3["n_merged_alerts"] == 2
    assert w3["lead_mean_h"] == 2.0

    w1 = evaluate_event_warnings(full_time, full_dst, issue_idx, pred, threshold=-50.0, mode="pre_1h")
    assert w1["n_events"] == 2
    assert w1["hits"] == 1
    assert w1["misses"] == 1
    assert w1["false_alarms"] == 1
    assert w1["lead_mean_h"] == 1.0

    # Persistence must produce 0 hits and 0 false alarms (never crosses while obs(t) > -50)
    pers = np.repeat(full_dst[issue_idx][:, None], 3, axis=1)
    wp = evaluate_event_warnings(full_time, full_dst, issue_idx, pers, threshold=-50.0, mode="pre_upto_3h")
    assert wp["hits"] == 0 and wp["false_alarms"] == 0 and wp["misses"] == 2


def test_obrien_mcpherron_2000_exact_and_fallback():
    om = OBrienMcPherron2000Model()
    dst_t = np.array([-20.0, -50.0, -30.0], dtype=np.float32)
    bz_t = np.array([-10.0, 5.0, np.nan], dtype=np.float32)
    v_t = np.array([600.0, 400.0, 500.0], dtype=np.float32)
    p_t = np.array([4.0, 2.0, 3.0], dtype=np.float32)

    preds, stats = om.predict_with_stats(dst_t, bz_t, v_t, p_t)
    assert stats["n_total"] == 3
    assert stats["n_fallback_persistence"] == 1
    assert abs(stats["fallback_ratio"] - 1.0 / 3.0) < 1e-9

    # Row 2 had NaN Bz -> exact persistence fallback
    np.testing.assert_allclose(preds[2], np.array([-30.0, -30.0, -30.0]), atol=1e-6)

    # Row 0 hand-checked formula: E = 6.0 mV/m, tau = 2.4*exp(9.74/10.69), Q = -4.4*(6-0.49), C = 7.26*2 - 11 = 3.52
    E = 6.0
    tau = 2.4 * np.exp(9.74 / (4.69 + E))
    Q = -4.4 * (E - 0.49)
    C = 7.26 * 2.0 - 11.0
    for h_idx, h in enumerate((1, 2, 3)):
        expected = C + (-20.0 - C) * np.exp(-h / tau) + Q * tau * (1.0 - np.exp(-h / tau))
        assert abs(float(preds[0, h_idx]) - expected) < 1e-4

    # Row 1 has northward Bz=+5 -> E=0, Q=0, pure exponential decay toward C
    assert preds[1, 2] > preds[1, 0] > -50.0


def test_cli_scripts_end_to_end_smoke(tmp_path):
    """Smoke-test run_guard, run_verify, and run_ablation CLI scripts (including plotting & csv.gz)."""
    import subprocess
    import sys
    from pathlib import Path

    raw, _ = _make_synthetic_raw(T=800, N=6, seed=11)
    npz_path = tmp_path / "hourly.npz"
    np.savez(npz_path, **raw, mlat_method=np.array("centered_dipole"))

    exp_root = Path(__file__).resolve().parents[1]
    py = sys.executable

    # Guard must pass
    r_guard = subprocess.run(
        [py, str(exp_root / "scripts/run_guard.py"), "--data", str(npz_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_guard.returncode == 0, f"Guard failed: {r_guard.stdout}\n{r_guard.stderr}"

    # Verify must output a finite float on last line
    out_verify = tmp_path / "verify.json"
    r_ver = subprocess.run(
        [py, str(exp_root / "scripts/run_verify.py"), "--data", str(npz_path), "--device", "cpu", "--epochs", "1", "--out-json", str(out_verify)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_ver.returncode == 0, f"Verify failed: {r_ver.stdout}\n{r_ver.stderr}"
    val_metric = float(r_ver.stdout.strip().splitlines()[-1])
    assert np.isfinite(val_metric) and val_metric > 0.0

    # Full ablation runner (2 seeds, 1 epoch, tiny bootstrap) must write all tables + PDF/PNG figs
    out_final = tmp_path / "final_out"
    r_abl = subprocess.run(
        [
            py,
            str(exp_root / "scripts/run_ablation.py"),
            "--data",
            str(npz_path),
            "--out-dir",
            str(out_final),
            "--device",
            "cpu",
            "--seeds",
            "42",
            "123",
            "--epochs",
            "1",
            "--n-boot",
            "100",
            "--block-len",
            "12",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_abl.returncode == 0, f"Ablation failed: {r_abl.stdout}\n{r_abl.stderr}"
    for fname in (
        "predictions_test.csv.gz",
        "metrics_per_seed.csv",
        "metrics_summary.csv",
        "bootstrap_paired_ci.json",
        "bootstrap_paired_ci.csv",
        "swap_graph_sensitivity.json",
        "event_warnings.csv",
        "metadata.json",
        "figures/fig1_model_comparison.pdf",
        "figures/fig1_model_comparison.png",
        "figures/fig3_event_warnings.pdf",
    ):
        assert (out_final / fname).exists(), f"Missing output artifact: {fname}"


