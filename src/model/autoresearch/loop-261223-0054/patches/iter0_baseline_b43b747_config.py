"""Centralized experiment configuration for AutoResearch iterations and final ablation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple


@dataclass
class ExperimentConfig:
    # Data & windowing
    history_hours: int = 12
    horizons: Tuple[int, int, int] = (1, 2, 3)
    baseline_window: int = 48          # Causal rolling median window (hours, 2 diurnal cycles) for main-field/secular removal
    baseline_min_periods: int = 6      # Minimum finite hours for causal rolling median
    val_start: str = "2022-01-01T00"
    test_start: str = "2023-01-01T00"

    # Graph construction (aligned with physics module: 12 consecutive dH from 13 points, overlap>=10, r>=0.7 positive weight)
    graph_signal: str = "dH_1h"        # "dH_1h" (12 dH from 13 pts [t-12..t]) or "H_window" (demeaned H in [t-11..t])
    graph_min_overlap: int = 10        # Minimum mutually finite hours in 12-step window
    graph_corr_threshold: float = 0.7  # Keep edges with r >= threshold
    graph_threshold_mode: str = "hard" # "hard": r if r>=thr else 0 (positive weight); "soft": max(0, r-thr)
    graph_corr_power: float = 1.0      # Exponent on positive correlation weight
    graph_topk: int = 0                # 0 = dense non-negative; >0 keeps top-k positive neighbors per node
    graph_norm: str = "sym"            # "sym" (D^-1/2 (A + lam I) D^-1/2) or "row" (D^-1 (A + lam I))
    graph_self_loop: float = 1.0       # Self-loop weight added before normalization
    geo_length_scale_km: float = 3500.0  # Distance decay scale for static geographic graph

    # Model architecture (shared across matched GNN variants)
    hidden_dim: int = 48
    global_dim: int = 32
    num_gnn_layers: int = 2
    gnn_use_interaction: bool = True   # Include (h - m) and (h * m) before nonlinearity
    gnn_pooling: str = "att_max_std"   # "att_max_std" or "att_max_mean"
    temporal_encoder: str = "gru"      # "gru" or "tcn"
    dropout: float = 0.15
    use_ar_skip: bool = True           # Explicit linear AR skip over past 12h Dst + Dst(t) persistence

    # Training hyperparameters
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    early_stop_patience: int = 7
    loss_type: str = "mse"             # "mse", "rmse", or "huber"
    huber_delta: float = 15.0
    lr_scheduler: str = "cosine"       # "cosine" or "plateau"
    num_threads: int = 2

    # Seeds
    val_seed: int = 42
    test_seeds: Tuple[int, ...] = (42, 123, 456)

    def to_dict(self) -> dict:
        return asdict(self)
