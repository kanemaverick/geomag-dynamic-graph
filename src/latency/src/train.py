"""Training, and inference utilities with strict resource & seed control."""

from __future__ import annotations

import copy
import hashlib
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from .config import ExperimentConfig
from .dataset import build_batch_adjacency
from .models import MLPIndexSW, NoGraphStationModel, StationGNN, count_parameters
GNN_MODES = ("gnn_identity", "gnn_static_geo", "gnn_dynamic_perm", "gnn_dynamic_obs")
ALL_MODEL_NAMES = (
    "persistence",
    "ridge_index_sw",
    "mlp_index_sw",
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
    if model_name == "mlp_index_sw":
        return MLPIndexSW(glob_in_dim=glob_in_dim, cfg=cfg)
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

    def __init__(self, data: SimpleNamespace, cfg: ExperimentConfig, device: torch.device):
        self.device = device
        self.origin = data.origin
        self.L = cfg.history_hours
        self.offsets = torch.arange(-self.L + 1, 1, dtype=torch.int64, device=device)
        self.horizons = torch.tensor(cfg.horizons, dtype=torch.int64, device=device)
        # Keep tensors on target device when CUDA is available (~200-350 MB VRAM), else CPU
        self.node_features = torch.from_numpy(data.node_features).to(device)
        self.global_features = torch.from_numpy(data.global_features).to(device)
        h_arr = data.dh_series
        self.h_series = torch.from_numpy(np.asarray(h_arr, dtype=np.float32)).to(device)
        self.index = torch.from_numpy(data.index).to(device)
        self.labels = torch.from_numpy(data.labels).to(device)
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
            index_t = self.index[idx_b]                               # (B,)
            index_hist = self.index[win_idx]                          # (B, L)
            index_hist_filled = torch.where(torch.isfinite(index_hist), index_hist, index_t.unsqueeze(1))
            index_delta_hist = index_hist_filled - index_t.unsqueeze(1)
            y_abs = self.labels[idx_b.unsqueeze(1) + self.horizons.unsqueeze(0)]  # (B, 3)
            yield {
                "x_node": x_node,
                "x_glob": x_glob,
                "h_win": h_win,
                "index_t": index_t,
                "index_delta_hist": index_delta_hist,
                "y_abs": y_abs,
                "t_idx": idx_b + self.origin,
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
        index_t = batch["index_t"]
        index_delta_hist = batch["index_delta_hist"]
        y_abs = batch["y_abs"]

        if model_name == "mlp_index_sw":
            pred = model(x_glob, index_t, index_delta_hist)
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
                pred = model(x_node, x_glob, node_valid, index_t, index_delta_hist)
            else:
                pred = model(x_node, x_glob, a_norm, node_valid, index_t, index_delta_hist)

        preds_all.append(pred.detach().cpu().numpy())
        targets_all.append(y_abs.detach().cpu().numpy())

    return np.concatenate(preds_all, axis=0).astype(np.float32), np.concatenate(targets_all, axis=0).astype(np.float32)


def train_single_model(
    model_name: str,
    data: SimpleNamespace,
    cfg: ExperimentConfig,
    seed: int,
    device: torch.device,
    scale: float,
    record,
    provider: VectorizedBatchProvider,
) -> TrainResult:
    """Train only on the training segment, checkpoint by validation RMSE in nT."""
    t0 = time.perf_counter()
    # Neural models — enforce bit-identical initialization & batch ordering per seed
    set_all_seeds(seed)
    node_in_dim = data.node_features.shape[-1]
    glob_in_dim = data.global_features.shape[-1]
    model = build_neural_model(model_name, node_in_dim, glob_in_dim, cfg).to(device)
    n_params = count_parameters(model)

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

    init_sha = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    record("START", model=model_name, seed=seed, num_params=n_params, init_sha256=init_sha)
    for epoch in range(1, cfg.epochs + 1):
        start_epoch = time.perf_counter()
        epoch_loss = torch.zeros((), device=device, dtype=torch.float64)
        model.train()
        for batch in provider.iter_batches("train", batch_size=cfg.batch_size, shuffle=True, seed=seed, epoch=epoch):
            x_glob = batch["x_glob"]
            index_t = batch["index_t"]
            index_delta_hist = batch["index_delta_hist"]
            y_abs = batch["y_abs"]

            optimizer.zero_grad(set_to_none=True)
            if model_name == "mlp_index_sw":
                pred = model(x_glob, index_t, index_delta_hist)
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
                    pred = model(x_node, x_glob, node_valid, index_t, index_delta_hist)
                else:
                    pred = model(x_node, x_glob, a_norm, node_valid, index_t, index_delta_hist)

            loss = compute_loss(pred, y_abs, cfg)
            epoch_loss += loss.detach() * y_abs.shape[0]
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        val_pred_ep, val_y_ep = predict_neural(model, model_name, provider, "val", cfg, perm_seed=seed)
        val_rmse_h, val_mean = compute_horizon_rmse(val_pred_ep.astype(float)*scale, val_y_ep.astype(float)*scale)
        train_loss = epoch_loss.item()*scale/len(provider.splits["train"])
        assert np.isfinite(train_loss) and np.isfinite(val_mean)
        record("EPOCH", model=model_name, seed=seed, epoch=epoch, lr=optimizer.param_groups[0]["lr"],
               epoch_seconds=time.perf_counter()-start_epoch, train_batch_loss=train_loss,
               val_rmse_h=val_rmse_h.tolist(), val_rmse_mean3=val_mean,
               improved=bool(val_mean < best_val_mean-1e-5))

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

    val_rmse_h, val_mean = compute_horizon_rmse(val_pred.astype(float)*scale, val_y.astype(float)*scale)
    assert abs(best_val_mean-val_mean)<1e-5
    return TrainResult(
        model_name=model_name, seed=seed, num_params=n_params, best_epoch=best_epoch,
        best_val_mean_rmse=val_mean, val_rmse_per_h=val_rmse_h.tolist(),
        train_seconds=time.perf_counter() - t0, val_pred=val_pred, test_pred=None,
        state_dict=best_state)
