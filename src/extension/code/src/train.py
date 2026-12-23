"""Training, inference, and graph-swap sensitivity utilities with strict resource & seed control."""

from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .dataset import (
    GeomagWindowDataset,
    PreparedData,
    build_batch_adjacency,
    build_tabular_dst_sw_features,
)
from .models import (
    LinearRidgeDstSW,
    MLPDstSW,
    NoGraphStationModel,
    OBrienMcPherron2000Model,
    PersistenceModel,
    StationGNN,
    count_parameters,
)

GNN_MODES = ("gnn_identity", "gnn_static_geo", "gnn_dynamic_perm", "gnn_dynamic_obs")
ALL_MODEL_NAMES = (
    "persistence",
    "obrien_mcpherron_2000",
    "ridge_dst_sw",
    "mlp_dst_sw",
    "nograph_station_gru",
    "gnn_identity",
    "gnn_static_geo",
    "gnn_dynamic_perm",
    "gnn_dynamic_obs",
)


def configure_resources(num_threads: int = 2) -> None:
    """Enforce CPU thread cap (<= 2 threads) and clean runtime settings."""
    t = max(1, min(int(num_threads), 2))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(t)
    torch.set_num_threads(t)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "cpu":
        return torch.device("cpu")
    if device_pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_loss(pred: torch.Tensor, target: torch.Tensor, cfg: ExperimentConfig) -> torch.Tensor:
    if cfg.loss_type == "mse":
        return F.mse_loss(pred, target)
    if cfg.loss_type == "rmse":
        # Horizon-balanced RMSE directly matching 3-horizon mean RMSE
        return torch.mean(torch.sqrt(torch.mean((pred - target) ** 2, dim=0) + 1e-6))
    if cfg.loss_type == "huber":
        return F.huber_loss(pred, target, delta=cfg.huber_delta)
    raise ValueError(f"Unknown loss_type: {cfg.loss_type}")


def compute_horizon_rmse(pred: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, float]:
    rmse_h = np.sqrt(np.mean((pred - target) ** 2, axis=0))
    return rmse_h.astype(np.float64), float(np.mean(rmse_h))


def _graph_mode_from_model_name(model_name: str) -> str:
    if model_name.startswith("gnn_"):
        return model_name[len("gnn_") :]
    raise ValueError(f"Not a GNN model name: {model_name}")


def build_neural_model(
    model_name: str,
    node_in_dim: int,
    glob_in_dim: int,
    cfg: ExperimentConfig,
) -> nn.Module:
    if model_name == "mlp_dst_sw":
        return MLPDstSW(glob_in_dim=glob_in_dim, cfg=cfg)
    if model_name == "nograph_station_gru":
        return NoGraphStationModel(node_in_dim=node_in_dim, glob_in_dim=glob_in_dim, cfg=cfg)
    if model_name in GNN_MODES:
        return StationGNN(node_in_dim=node_in_dim, glob_in_dim=glob_in_dim, cfg=cfg)
    raise ValueError(f"Unknown neural model_name: {model_name}")


@dataclass
class TrainResult:
    model_name: str
    seed: int
    num_params: int
    best_epoch: int
    best_val_mean_rmse: float
    val_rmse_per_h: List[float]
    train_seconds: float
    val_pred: np.ndarray              # (N_val, 3)
    test_pred: Optional[np.ndarray]   # (N_test, 3) if requested
    state_dict: Optional[Dict[str, torch.Tensor]] = None
    extra: Optional[Dict[str, object]] = None


class VectorizedBatchProvider:
    """Zero-copy vectorized batch slicer (GPU-resident when CUDA is used, CPU float32 otherwise).

    Guarantees identical batch ordering across controlled models for any given (seed, epoch).
    """

    def __init__(self, data: PreparedData, cfg: ExperimentConfig, device: torch.device):
        self.device = device
        self.L = cfg.history_hours
        self.offsets = torch.arange(-self.L + 1, 1, dtype=torch.int64, device=device)
        self.horizons = torch.tensor(cfg.horizons, dtype=torch.int64, device=device)
        # Keep tensors on target device when CUDA is available (~200-350 MB VRAM), else CPU
        self.node_features = torch.from_numpy(data.node_features).to(device)
        self.global_features = torch.from_numpy(data.global_features).to(device)
        h_arr = data.dh_series if cfg.graph_signal == "dH_1h" else data.h_series
        self.h_series = torch.from_numpy(np.asarray(h_arr, dtype=np.float32)).to(device)
        self.dst = torch.from_numpy(data.dst).to(device)
        self.static_geo = torch.from_numpy(data.static_geo_adj).to(device)
        self.splits = {
            k: torch.from_numpy(v.astype(np.int64)).to(device)
            for k, v in data.split_indices.items()
        }

    def iter_batches(self, split: str, batch_size: int, shuffle: bool = False, seed: int = 42, epoch: int = 0):
        indices = self.splits[split]
        M = len(indices)
        if shuffle:
            g = torch.Generator(device="cpu")
            g.manual_seed(int(seed) * 1009 + int(epoch) * 97 + 1)
            perm = torch.randperm(M, generator=g).to(self.device)
            indices = indices[perm]

        for start in range(0, M, batch_size):
            idx_b = indices[start : start + batch_size]           # (B,)
            win_idx = idx_b.unsqueeze(1) + self.offsets.unsqueeze(0)  # (B, L)
            x_node = self.node_features[win_idx]                  # (B, L, N, F_n)
            x_glob = self.global_features[win_idx]                # (B, L, F_g)
            h_win = self.h_series[win_idx]                        # (B, L, N)
            dst_t = self.dst[idx_b]                               # (B,)
            dst_hist = self.dst[win_idx]                          # (B, L)
            dst_hist_filled = torch.where(torch.isfinite(dst_hist), dst_hist, dst_t.unsqueeze(1))
            dst_delta_hist = dst_hist_filled - dst_t.unsqueeze(1)
            y_abs = self.dst[idx_b.unsqueeze(1) + self.horizons.unsqueeze(0)]  # (B, 3)
            yield {
                "x_node": x_node,
                "x_glob": x_glob,
                "h_win": h_win,
                "dst_t": dst_t,
                "dst_delta_hist": dst_delta_hist,
                "y_abs": y_abs,
                "t_idx": idx_b,
            }


@torch.no_grad()
def predict_neural(
    model: nn.Module,
    model_name: str,
    provider: VectorizedBatchProvider,
    split: str,
    cfg: ExperimentConfig,
    perm_seed: int,
    override_graph_mode: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference via VectorizedBatchProvider and return (preds, targets) of shape (N, 3)."""
    model.eval()
    preds_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []

    is_gnn = model_name in GNN_MODES
    graph_mode = override_graph_mode if override_graph_mode is not None else (
        _graph_mode_from_model_name(model_name) if is_gnn else "identity"
    )

    for batch in provider.iter_batches(split, batch_size=cfg.batch_size * 2, shuffle=False):
        x_glob = batch["x_glob"]
        dst_t = batch["dst_t"]
        dst_delta_hist = batch["dst_delta_hist"]
        y_abs = batch["y_abs"]

        if model_name == "mlp_dst_sw":
            pred = model(x_glob, dst_t, dst_delta_hist)
        else:
            x_node = batch["x_node"]
            h_win = batch["h_win"]
            t_idx = batch["t_idx"]
            a_norm, node_valid = build_batch_adjacency(
                graph_mode=graph_mode,
                h_windows=h_win,
                static_geo_adj=provider.static_geo,
                sample_indices=t_idx,
                cfg=cfg,
                perm_seed=perm_seed,
            )
            if model_name == "nograph_station_gru":
                pred = model(x_node, x_glob, node_valid, dst_t, dst_delta_hist)
            else:
                pred = model(x_node, x_glob, a_norm, node_valid, dst_t, dst_delta_hist)

        preds_all.append(pred.detach().cpu().numpy())
        targets_all.append(y_abs.detach().cpu().numpy())

    return np.concatenate(preds_all, axis=0).astype(np.float32), np.concatenate(targets_all, axis=0).astype(np.float32)


def train_single_model(
    model_name: str,
    data: PreparedData,
    cfg: ExperimentConfig,
    seed: int,
    device: torch.device,
    eval_test: bool = False,
    keep_state_dict: bool = False,
) -> TrainResult:
    """Train one model (analytical or PyTorch) with strict seed and sample control."""
    t0 = time.perf_counter()

    # Non-neural baselines
    if model_name == "persistence":
        val_idx = data.split_indices["val"]
        test_idx = data.split_indices["test"]
        pers = PersistenceModel()
        val_pred = pers.predict(data.dst[val_idx])
        val_y = data.dst[val_idx[:, None] + np.array([1, 2, 3])[None, :]]
        val_rmse_h, val_mean = compute_horizon_rmse(val_pred, val_y)
        test_pred = pers.predict(data.dst[test_idx]) if eval_test else None
        return TrainResult(
            model_name=model_name,
            seed=seed,
            num_params=0,
            best_epoch=0,
            best_val_mean_rmse=val_mean,
            val_rmse_per_h=val_rmse_h.tolist(),
            train_seconds=time.perf_counter() - t0,
            val_pred=val_pred,
            test_pred=test_pred,
        )

    if model_name == "obrien_mcpherron_2000":
        val_idx = data.split_indices["val"]
        test_idx = data.split_indices["test"]
        om = OBrienMcPherron2000Model()
        val_pred, val_stats = om.predict_with_stats(
            data.dst[val_idx], data.bz[val_idx], data.speed[val_idx], data.pressure[val_idx], cfg.horizons
        )
        val_y = data.dst[val_idx[:, None] + np.array([1, 2, 3])[None, :]]
        val_rmse_h, val_mean = compute_horizon_rmse(val_pred, val_y)
        test_pred = None
        extra_info: Dict[str, object] = {
            "val_driver_stats": val_stats,
            "calibration_note": "Original O'Brien & McPherron (2000) fit restricted to Dst > -150 nT; causal fixed-driver analytical baseline (not operational full-driver model).",
            "doi": "https://doi.org/10.1029/1998JA000437",
        }
        if eval_test:
            test_pred, test_stats = om.predict_with_stats(
                data.dst[test_idx], data.bz[test_idx], data.speed[test_idx], data.pressure[test_idx], cfg.horizons
            )
            extra_info["test_driver_stats"] = test_stats
        return TrainResult(
            model_name=model_name,
            seed=seed,
            num_params=0,
            best_epoch=0,
            best_val_mean_rmse=val_mean,
            val_rmse_per_h=val_rmse_h.tolist(),
            train_seconds=time.perf_counter() - t0,
            val_pred=val_pred,
            test_pred=test_pred,
            extra=extra_info,
        )

    if model_name == "ridge_dst_sw":
        X_tr, dst_tr, y_tr = build_tabular_dst_sw_features(data, data.split_indices["train"], cfg.history_hours)
        X_va, dst_va, y_va = build_tabular_dst_sw_features(data, data.split_indices["val"], cfg.history_hours)
        ridge = LinearRidgeDstSW()
        ridge.fit(X_tr, dst_tr, y_tr, X_va, dst_va, y_va)
        val_pred = ridge.predict(X_va, dst_va)
        val_rmse_h, val_mean = compute_horizon_rmse(val_pred, y_va)
        test_pred = None
        if eval_test:
            X_te, dst_te, _ = build_tabular_dst_sw_features(data, data.split_indices["test"], cfg.history_hours)
            test_pred = ridge.predict(X_te, dst_te)
        return TrainResult(
            model_name=model_name,
            seed=seed,
            num_params=ridge.num_parameters(),
            best_epoch=0,
            best_val_mean_rmse=val_mean,
            val_rmse_per_h=val_rmse_h.tolist(),
            train_seconds=time.perf_counter() - t0,
            val_pred=val_pred,
            test_pred=test_pred,
            extra={"best_alpha": ridge.best_alpha},
        )

    # Neural models — enforce bit-identical initialization & batch ordering per seed
    set_all_seeds(seed)
    node_in_dim = data.node_features.shape[-1]
    glob_in_dim = data.global_features.shape[-1]
    model = build_neural_model(model_name, node_in_dim, glob_in_dim, cfg).to(device)
    n_params = count_parameters(model)

    provider = VectorizedBatchProvider(data, cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    is_gnn = model_name in GNN_MODES
    graph_mode = _graph_mode_from_model_name(model_name) if is_gnn else "identity"

    best_val_mean = float("inf")
    best_val_rmse_h = [float("inf")] * 3
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for batch in provider.iter_batches("train", batch_size=cfg.batch_size, shuffle=True, seed=seed, epoch=epoch):
            x_glob = batch["x_glob"]
            dst_t = batch["dst_t"]
            dst_delta_hist = batch["dst_delta_hist"]
            y_abs = batch["y_abs"]

            optimizer.zero_grad(set_to_none=True)
            if model_name == "mlp_dst_sw":
                pred = model(x_glob, dst_t, dst_delta_hist)
            else:
                x_node = batch["x_node"]
                h_win = batch["h_win"]
                t_idx = batch["t_idx"]
                a_norm, node_valid = build_batch_adjacency(
                    graph_mode=graph_mode,
                    h_windows=h_win,
                    static_geo_adj=provider.static_geo,
                    sample_indices=t_idx,
                    cfg=cfg,
                    perm_seed=seed,
                )
                if model_name == "nograph_station_gru":
                    pred = model(x_node, x_glob, node_valid, dst_t, dst_delta_hist)
                else:
                    pred = model(x_node, x_glob, a_norm, node_valid, dst_t, dst_delta_hist)

            loss = compute_loss(pred, y_abs, cfg)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        val_pred_ep, val_y_ep = predict_neural(model, model_name, provider, "val", cfg, perm_seed=seed)
        val_rmse_h, val_mean = compute_horizon_rmse(val_pred_ep, val_y_ep)
        print("EPOCH",model_name,cfg.graph_threshold_mode,seed,epoch,optimizer.param_groups[0]["lr"],
              *val_rmse_h.tolist(),val_mean,flush=True)

        if cfg.lr_scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_mean)

        if np.isfinite(val_mean) and val_mean < best_val_mean - 1e-5:
            best_val_mean = val_mean
            best_val_rmse_h = val_rmse_h.tolist()
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    val_pred, val_y = predict_neural(model, model_name, provider, "val", cfg, perm_seed=seed)
    val_rmse_h, val_mean = compute_horizon_rmse(val_pred, val_y)

    test_pred = None
    if eval_test:
        test_pred, _ = predict_neural(model, model_name, provider, "test", cfg, perm_seed=seed)

    return TrainResult(
        model_name=model_name,
        seed=seed,
        num_params=n_params,
        best_epoch=best_epoch,
        best_val_mean_rmse=val_mean,
        val_rmse_per_h=val_rmse_h.tolist(),
        train_seconds=time.perf_counter() - t0,
        val_pred=val_pred,
        test_pred=test_pred,
        state_dict=best_state if keep_state_dict else None,
    )


def evaluate_swap_graph_sensitivity(
    state_dict: Dict[str, torch.Tensor],
    data: PreparedData,
    split: str,
    cfg: ExperimentConfig,
    seed: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Test whether a trained StationGNN is genuinely sensitive when swapping ONLY A on identical samples."""
    model = StationGNN(
        node_in_dim=data.node_features.shape[-1],
        glob_in_dim=data.global_features.shape[-1],
        cfg=cfg,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    provider = VectorizedBatchProvider(data, cfg, device)

    preds: Dict[str, np.ndarray] = {}
    y_true = None
    for mode in ("dynamic_obs", "dynamic_perm", "static_geo", "identity"):
        p, y = predict_neural(
            model,
            model_name="gnn_dynamic_obs",
            provider=provider,
            split=split,
            cfg=cfg,
            perm_seed=seed,
            override_graph_mode=mode,
        )
        preds[mode] = p
        y_true = y

    base_p = preds["dynamic_obs"]
    report: Dict[str, Dict[str, float]] = {}
    for mode, p in preds.items():
        rmse_h, mean_rmse = compute_horizon_rmse(p, y_true)
        diff = np.abs(p - base_p)
        report[mode] = {
            "mean_rmse": float(mean_rmse),
            "rmse_h1": float(rmse_h[0]),
            "rmse_h2": float(rmse_h[1]),
            "rmse_h3": float(rmse_h[2]),
            "mean_abs_diff_vs_obs_nT": float(np.mean(diff)),
            "p95_abs_diff_vs_obs_nT": float(np.percentile(diff, 95)),
            "max_abs_diff_vs_obs_nT": float(np.max(diff)),
            "delta_mean_rmse_vs_obs": float(mean_rmse - compute_horizon_rmse(base_p, y_true)[1]),
        }
    return report
