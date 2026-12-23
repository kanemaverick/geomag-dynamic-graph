"""Lightweight models for 5/10/15-min SYM-H extrapolation.

All four GNN variants (gnn_identity, gnn_magknn, gnn_shuffled, gnn_dynamic)
instantiate the EXACT SAME StationGNN class with identical architecture,
identical parameter count, identical seed initialization, and identical node
and global inputs — differing ONLY in the supplied normalized adjacency matrix A.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalSequenceEncoder(nn.Module):
    """Lightweight temporal 1D-CNN encoder over 15-min global OMNI history."""

    def __init__(self, in_dim: int = 15, hidden_dim: int = 24) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, global_seq: torch.Tensor) -> torch.Tensor:
        # global_seq: (B, T=15, C=15)
        x = global_seq.transpose(1, 2)  # (B, C, T)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x_last = x[:, :, -1]
        x_mean = x.mean(dim=-1)
        out = self.proj(torch.cat([x_last, x_mean], dim=-1))
        return F.gelu(self.norm(out))


class GlobalMLP(nn.Module):
    """Global-only neural baseline (historical SYM-H + solar wind, no stations)."""

    def __init__(self, global_in_dim: int = 15, hidden_dim: int = 24, dropout: float = 0.15) -> None:
        super().__init__()
        self.global_enc = GlobalSequenceEncoder(in_dim=global_in_dim, hidden_dim=hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        node_seq: torch.Tensor,
        node_coord: torch.Tensor,
        node_mask: torch.Tensor,
        adj: torch.Tensor,
        global_seq: torch.Tensor,
        symh_t: torch.Tensor,
    ) -> torch.Tensor:
        z_g = self.global_enc(global_seq)
        delta = self.head(z_g)
        return symh_t.unsqueeze(-1) + delta


class ExplicitMPLayer(nn.Module):
    """Explicit message passing with separated self & neighbor transforms + nonlinearity."""

    def __init__(self, hidden_dim: int = 24, dropout: float = 0.15) -> None:
        super().__init__()
        self.lin_self = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_neigh = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D), adj: (B, N, N), node_mask: (B, N)
        m = torch.bmm(adj, h)
        upd = F.gelu(self.lin_self(h) + self.lin_neigh(m))
        h_next = self.norm(h + self.drop(upd))
        return h_next * node_mask.unsqueeze(-1)


class StationGNN(nn.Module):
    """Compact station-graph + global-sequence residual multi-horizon predictor.

    Architecture:
      1. Shared station temporal encoder (1D-CNN on 15-min [dN, dE, dZ, mask])
         + spatial coords [sin(MLT), cos(MLT), mlat_std, valid_frac] -> d=24
      2. 2 layers of explicit message passing -> GELU -> residual LayerNorm
      3. Masked attention pooling + masked max pooling (avoids mean-pooling graph collapse)
      4. Global sequence encoder (shared design with GlobalMLP) -> d=24
      5. Fusion MLP -> residual prediction SYM-H(t) + delta_hat(+5, +10, +15)
    """

    def __init__(
        self,
        node_seq_dim: int = 4,
        node_coord_dim: int = 4,
        global_in_dim: int = 15,
        node_conv_dim: int = 16,
        hidden_dim: int = 24,
        num_mp_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.node_conv1 = nn.Conv1d(node_seq_dim, node_conv_dim, kernel_size=3, padding=1)
        self.node_conv2 = nn.Conv1d(node_conv_dim, node_conv_dim, kernel_size=3, padding=1)
        self.node_in_proj = nn.Linear(node_conv_dim * 2 + node_coord_dim, hidden_dim)
        self.node_in_norm = nn.LayerNorm(hidden_dim)

        self.mp_layers = nn.ModuleList(
            [ExplicitMPLayer(hidden_dim=hidden_dim, dropout=dropout) for _ in range(num_mp_layers)]
        )

        # Masked attention pooling + masked max pooling
        self.attn_u = nn.Linear(hidden_dim, hidden_dim // 2)
        self.attn_v = nn.Linear(hidden_dim // 2, 1)
        self.pool_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.pool_norm = nn.LayerNorm(hidden_dim)

        self.global_enc = GlobalSequenceEncoder(in_dim=global_in_dim, hidden_dim=hidden_dim)

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        node_seq: torch.Tensor,
        node_coord: torch.Tensor,
        node_mask: torch.Tensor,
        adj: torch.Tensor,
        global_seq: torch.Tensor,
        symh_t: torch.Tensor,
    ) -> torch.Tensor:
        B, N, T, C = node_seq.shape
        x = node_seq.reshape(B * N, T, C).transpose(1, 2)  # (B*N, C, T)
        x = F.gelu(self.node_conv1(x))
        x = F.gelu(self.node_conv2(x))
        x_last = x[:, :, -1]
        x_mean = x.mean(dim=-1)
        x_temp = torch.cat([x_last, x_mean], dim=-1).reshape(B, N, -1)

        h = self.node_in_proj(torch.cat([x_temp, node_coord], dim=-1))
        h = F.gelu(self.node_in_norm(h))
        h = h * node_mask.unsqueeze(-1)

        for layer in self.mp_layers:
            h = layer(h, adj, node_mask)

        # Masked attention pooling
        logits = self.attn_v(torch.tanh(self.attn_u(h))).squeeze(-1)  # (B, N)
        neg_inf = torch.full_like(logits, -1e9)
        masked_logits = torch.where(node_mask > 0.5, logits, neg_inf)
        alpha = F.softmax(masked_logits, dim=-1) * node_mask
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        z_attn = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # (B, D)

        # Masked max pooling
        mask_3d = (node_mask > 0.5).unsqueeze(-1)
        h_for_max = torch.where(mask_3d, h, torch.full_like(h, -1e9))
        z_max = h_for_max.max(dim=1).values  # (B, D)

        z_graph = F.gelu(self.pool_norm(self.pool_proj(torch.cat([z_attn, z_max], dim=-1))))
        z_global = self.global_enc(global_seq)

        delta = self.head(torch.cat([z_graph, z_global], dim=-1))
        return symh_t.unsqueeze(-1) + delta


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fit_global_ridge(
    X_train: np.ndarray,
    symh_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    symh_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
) -> Tuple[np.ndarray, np.ndarray, float, Dict[float, float]]:
    """Closed-form multi-output Ridge predicting delta SYM-H, alpha tuned strictly on validation MSE."""
    # Flatten (M, 15, 15) -> (M, 225)
    Xf_tr = X_train.reshape(X_train.shape[0], -1).astype(np.float64)
    Xf_va = X_val.reshape(X_val.shape[0], -1).astype(np.float64)
    dy_tr = (y_train - symh_train[:, None]).astype(np.float64)

    # Center features & target on train so intercept is unpenalized
    x_mu = Xf_tr.mean(axis=0, keepdims=True)
    y_mu = dy_tr.mean(axis=0, keepdims=True)
    Xc_tr = Xf_tr - x_mu
    yc_tr = dy_tr - y_mu
    Xc_va = Xf_va - x_mu

    XtX = Xc_tr.T @ Xc_tr
    Xty = Xc_tr.T @ yc_tr
    d = Xc_tr.shape[1]
    eye = np.eye(d, dtype=np.float64)

    best_alpha = alphas[0]
    best_mse = float("inf")
    best_W = None
    best_b = None
    val_mses: Dict[float, float] = {}

    for alpha in alphas:
        W = np.linalg.solve(XtX + alpha * eye, Xty)  # (d, 3)
        b = (y_mu - x_mu @ W).reshape(-1)  # (3,)
        pred_va = symh_val[:, None] + (Xf_va @ W + b[None, :])
        mse = float(np.mean((pred_va - y_val) ** 2))
        val_mses[float(alpha)] = mse
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_W = W
            best_b = b

    assert best_W is not None and best_b is not None
    return best_W, best_b, best_alpha, val_mses


def predict_global_ridge(
    W: np.ndarray, b: np.ndarray, X: np.ndarray, symh_t: np.ndarray
) -> np.ndarray:
    Xf = X.reshape(X.shape[0], -1).astype(np.float64)
    return (symh_t[:, None] + (Xf @ W + b[None, :])).astype(np.float32)
