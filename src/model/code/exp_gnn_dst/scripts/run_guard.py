#!/usr/bin/env python3
"""AutoResearch Guard script: verifies zero temporal leakage, finite predictions, identical samples,
matched GNN parameter counts, P A P^T spectral invariance, and non-degenerate graph sensitivity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

import numpy as np
import torch

from src.config import ExperimentConfig
from src.dataset import (
    GeomagWindowDataset,
    build_batch_adjacency,
    load_hourly_npz,
    prepare_dataset,
)
from src.models import StationGNN, count_parameters
from src.train import GNN_MODES, configure_resources, set_all_seeds


def _check_split_isolation(data, cfg: ExperimentConfig) -> None:
    tr = data.split_indices["train"]
    va = data.split_indices["val"]
    te = data.split_indices["test"]
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0, "Empty split detected"
    max_h = max(cfg.horizons)
    L_iso = data.isolation_hours
    # Train target max index < Val lookback min index
    assert tr.max() + max_h < va.min() - L_iso + 1 or tr.max() + max_h < va.min(), "Train target overlaps Val!"
    assert tr.max() + max_h <= va.min() - L_iso, (
        f"Insufficient isolation between Train ({tr.max()}+{max_h}) and Val ({va.min()}-{L_iso})"
    )
    assert va.max() + max_h <= te.min() - L_iso, (
        f"Insufficient isolation between Val ({va.max()}+{max_h}) and Test ({te.min()}-{L_iso})"
    )


def _check_future_perturbation_invariance(raw, meta, cfg: ExperimentConfig) -> None:
    """Perturb all observations strictly after probe time t0 and verify features & graph at t0 are identical."""
    data_orig = prepare_dataset(raw, meta, cfg)
    va = data_orig.split_indices["val"]
    t_probe = int(va[len(va) // 2])

    raw_pert = {k: v.copy() for k, v in raw.items()}
    # Corrupt everything strictly after t_probe (note: normalization stats are train-only, and t_probe is in val!)
    raw_pert["B"][t_probe + 1 :] = raw_pert["B"][t_probe + 1 :] + 5e4
    raw_pert["dst"][t_probe + 1 :] = -999.0
    raw_pert["bz"][t_probe + 1 :] = -500.0
    raw_pert["speed"][t_probe + 1 :] = 3000.0
    raw_pert["density"][t_probe + 1 :] = 500.0
    raw_pert["pressure"][t_probe + 1 :] = 200.0

    data_pert = prepare_dataset(raw_pert, meta, cfg)
    L = cfg.history_hours
    s0, s1 = t_probe - L + 1, t_probe + 1

    np.testing.assert_allclose(
        data_orig.node_features[s0:s1], data_pert.node_features[s0:s1], atol=0.0, rtol=0.0
    )
    np.testing.assert_allclose(
        data_orig.global_features[s0:s1], data_pert.global_features[s0:s1], atol=0.0, rtol=0.0
    )
    h_orig = data_orig.dh_series[s0:s1] if cfg.graph_signal == "dH_1h" else data_orig.h_series[s0:s1]
    h_pert = data_pert.dh_series[s0:s1] if cfg.graph_signal == "dH_1h" else data_pert.h_series[s0:s1]
    np.testing.assert_allclose(
        np.nan_to_num(h_orig, nan=-12345.0), np.nan_to_num(h_pert, nan=-12345.0), atol=0.0, rtol=0.0
    )


def _check_matched_params_and_graph_sensitivity(data, cfg: ExperimentConfig) -> None:
    node_dim = data.node_features.shape[-1]
    glob_dim = data.global_features.shape[-1]

    param_counts = {}
    for m in GNN_MODES:
        set_all_seeds(cfg.val_seed)
        model = StationGNN(node_dim, glob_dim, cfg)
        param_counts[m] = count_parameters(model)
    assert len(set(param_counts.values())) == 1, f"Mismatched GNN param counts: {param_counts}"

    # Check P A P^T spectral preservation and non-degenerate graph sensitivity on a real batch
    ds = GeomagWindowDataset(data, "val", cfg)
    n_take = min(32, len(ds))
    batch_items = [ds[i] for i in range(n_take)]
    x_node = torch.stack([b["x_node"] for b in batch_items])
    x_glob = torch.stack([b["x_glob"] for b in batch_items])
    h_win = torch.stack([b["h_win"] for b in batch_items])
    dst_t = torch.stack([b["dst_t"] for b in batch_items])
    dst_dh = torch.stack([b["dst_delta_hist"] for b in batch_items])
    t_idx = torch.stack([b["t_idx"] for b in batch_items])
    static_geo = torch.from_numpy(data.static_geo_adj)

    a_obs, mask_obs = build_batch_adjacency("dynamic_obs", h_win, static_geo, t_idx, cfg, perm_seed=cfg.val_seed)
    a_perm, mask_perm = build_batch_adjacency("dynamic_perm", h_win, static_geo, t_idx, cfg, perm_seed=cfg.val_seed)
    a_geo, _ = build_batch_adjacency("static_geo", h_win, static_geo, t_idx, cfg, perm_seed=cfg.val_seed)
    a_id, _ = build_batch_adjacency("identity", h_win, static_geo, t_idx, cfg, perm_seed=cfg.val_seed)

    assert torch.all(torch.isfinite(a_obs)) and torch.all(a_obs >= 0.0), "Invalid dynamic_obs adjacency"
    assert torch.all(torch.isfinite(a_perm)) and torch.all(a_perm >= 0.0), "Invalid dynamic_perm adjacency"
    assert torch.equal(mask_obs, mask_perm), "Node mask mismatch between obs and perm"

    # Eigenvalue spectrum of P A P^T must match A_obs identically
    eig_obs = torch.linalg.eigvalsh(a_obs)
    eig_perm = torch.linalg.eigvalsh(a_perm)
    max_eig_diff = float(torch.max(torch.abs(eig_obs - eig_perm)).item())
    assert max_eig_diff < 1e-4, f"P A P^T spectrum mismatch: max_eig_diff={max_eig_diff}"

    # Non-degenerate graph sensitivity check
    set_all_seeds(cfg.val_seed)
    model = StationGNN(node_dim, glob_dim, cfg)
    model.eval()
    with torch.no_grad():
        y_obs = model(x_node, x_glob, a_obs, mask_obs, dst_t, dst_dh)
        y_geo = model(x_node, x_glob, a_geo, mask_obs, dst_t, dst_dh)
        y_id = model(x_node, x_glob, a_id, mask_obs, dst_t, dst_dh)

    assert torch.all(torch.isfinite(y_obs)) and torch.all(torch.isfinite(y_geo)) and torch.all(torch.isfinite(y_id))
    diff_geo_id = float(torch.max(torch.abs(y_geo - y_id)).item())
    assert diff_geo_id > 1e-6, f"Graph appears degenerate (static_geo vs identity max diff = {diff_geo_id})"


def _check_last_verify_outputs(data) -> None:
    pred_file = EXP_ROOT / "outputs/last_verify_preds.npz"
    if not pred_file.exists():
        return
    with np.load(pred_file, allow_pickle=False) as z:
        val_idx = z["val_idx"]
        val_pred = z["val_pred"]
        val_y = z["val_y"]
    assert np.array_equal(val_idx, data.split_indices["val"]), "Verify predictions sample indices mismatch!"
    assert val_pred.shape == val_y.shape == (len(val_idx), 3), "Verify prediction shape mismatch!"
    assert np.all(np.isfinite(val_pred)), "Non-finite predictions in last_verify_preds.npz!"


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoResearch Guard: leak, finiteness, sample & graph checks")
    parser.add_argument("--data", type=str, default="../../data/hourly.npz")
    args = parser.parse_args()

    cfg = ExperimentConfig()
    configure_resources(cfg.num_threads)

    data_path = (EXP_ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    if not data_path.exists():
        print(f"GUARD_FAIL: Data file not found: {data_path}", file=sys.stderr)
        return 2

    raw, meta = load_hourly_npz(data_path)
    data = prepare_dataset(raw, meta, cfg)

    _check_split_isolation(data, cfg)
    _check_future_perturbation_invariance(raw, meta, cfg)
    _check_matched_params_and_graph_sensitivity(data, cfg)
    _check_last_verify_outputs(data)

    print("GUARD_PASS: no-leakage, split-isolation, finite-preds, matched-params, PAP^T-spectrum, graph-sensitivity OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
