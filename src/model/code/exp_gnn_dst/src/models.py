"""Models for geomagnetic Dst forecasting and controlled graph-structure ablations.

Includes:
- PersistenceBaseline: Dst_hat(t+h) = Dst(t)
- LinearRidgeDstSW: Closed-form Ridge regression on past 12h Dst + NASA solar wind & coupling
- MLPDstSW: Neural MLP on past 12h Dst + solar wind with Dst AR residual skip
- NoGraphStationGRU: All-station temporal GRU/TCN encoder + nonlinear readout WITHOUT graph MP
- StationGNN: Strictly matched-parameter GNN used identically for:
    * gnn_identity     (A = I)
    * gnn_static_geo   (A = A_geo)
    * gnn_dynamic_perm (A = P A_obs P^T, edge-only permutation)
    * gnn_dynamic_obs  (A = A_obs)
  Uses multi-layer nonlinear message passing with local contrast (h - m) and coherent
  interaction (h * m), followed by masked attention + max + std/mean pooling so graph
  structure cannot be washed out by uniform averaging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ExperimentConfig


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class PersistenceModel:
    """Analytical persistence baseline: predicts Dst(t+h) = Dst(t)."""

    def predict(self, dst_t: np.ndarray) -> np.ndarray:
        return np.repeat(dst_t[:, None].astype(np.float32), 3, axis=1)


class OBrienMcPherron2000Model:
    """Causal analytical ring-current baseline (O'Brien & McPherron, 2000, doi:10.1029/1998JA000437).

    Holds ONLY the completed current hour t's solar-wind drivers (V, Bz, P) fixed and integrates
    analytically forward by h = 1, 2, 3 h (zero future driver access):
      E = 1e-3 * V * max(-Bz, 0) [mV/m]
      tau = 2.4 * exp(9.74 / (4.69 + E)) [h]
      Q = -4.4 * max(E - 0.49, 0) [nT/h]
      C = 7.26 * sqrt(P) - 11.0 [nT]
      Dst_hat(t+h) = C + (Dst(t) - C) * exp(-h / tau) + Q * tau * (1 - exp(-h / tau))
    Falls back to persistence Dst(t) whenever V(t), Bz(t), or P(t) is missing/non-finite.
    Note: Original empirical fit was calibrated for Dst > -150 nT; this is a causal analytical
    fixed-driver baseline rather than the operational full-driver model.
    """

    def predict_with_stats(
        self,
        dst_t: np.ndarray,
        bz_t: np.ndarray,
        speed_t: np.ndarray,
        pressure_t: np.ndarray,
        horizons: Tuple[int, int, int] = (1, 2, 3),
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        dst64 = dst_t.astype(np.float64)
        bz64 = bz_t.astype(np.float64)
        v64 = speed_t.astype(np.float64)
        p64 = pressure_t.astype(np.float64)

        valid_driver = (
            np.isfinite(dst64)
            & np.isfinite(bz64)
            & np.isfinite(v64)
            & np.isfinite(p64)
            & (v64 >= 0.0)
            & (p64 >= 0.0)
        )
        n_total = int(len(dst64))
        n_fallback = int(np.sum(~valid_driver))
        fallback_ratio = float(n_fallback / n_total) if n_total > 0 else 0.0

        # Default to persistence
        preds = np.repeat(dst64[:, None], len(horizons), axis=1)
        if np.any(valid_driver):
            d_v = dst64[valid_driver]
            bz_v = bz64[valid_driver]
            v_v = v64[valid_driver]
            p_v = p64[valid_driver]

            E = 1e-3 * v_v * np.maximum(-bz_v, 0.0)
            tau = 2.4 * np.exp(9.74 / (4.69 + E))
            Q = -4.4 * np.maximum(E - 0.49, 0.0)
            C = 7.26 * np.sqrt(p_v) - 11.0

            h_arr = np.asarray(horizons, dtype=np.float64)[None, :]  # (1, 3)
            exp_term = np.exp(-h_arr / tau[:, None])
            pred_v = C[:, None] + (d_v - C)[:, None] * exp_term + (Q * tau)[:, None] * (1.0 - exp_term)
            preds[valid_driver] = pred_v

        stats = {
            "n_total": n_total,
            "n_driver_valid": int(n_total - n_fallback),
            "n_fallback_persistence": n_fallback,
            "fallback_ratio": fallback_ratio,
        }
        return preds.astype(np.float32), stats


class LinearRidgeDstSW:
    """Multi-output Ridge regression on past 12h Dst + solar wind predicting residual Dst(t+h) - Dst(t)."""

    def __init__(self, alphas: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)):
        self.alphas = alphas
        self.best_alpha: float = 100.0
        self.W: Optional[np.ndarray] = None  # (D+1, 3)

    @staticmethod
    def _solve(X: np.ndarray, Y_res: np.ndarray, alpha: float) -> np.ndarray:
        n, d = X.shape
        X64 = np.concatenate([X.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1)
        Y64 = Y_res.astype(np.float64)
        gram = X64.T @ X64
        reg = np.eye(d + 1, dtype=np.float64) * alpha
        reg[-1, -1] = 0.0  # Do not penalize intercept
        rhs = X64.T @ Y64
        W = np.linalg.solve(gram + reg, rhs)
        return W

    def fit(
        self,
        X_train: np.ndarray,
        dst_t_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        dst_t_val: np.ndarray,
        y_val: np.ndarray,
    ) -> float:
        y_res_tr = y_train - dst_t_train[:, None]
        best_rmse = float("inf")
        best_w = None
        best_alpha = self.alphas[0]
        for a in self.alphas:
            W = self._solve(X_train, y_res_tr, a)
            pred_val = self._predict_with_w(X_val, dst_t_val, W)
            rmse_h = np.sqrt(np.mean((pred_val - y_val) ** 2, axis=0))
            mean_rmse = float(np.mean(rmse_h))
            if mean_rmse < best_rmse:
                best_rmse = mean_rmse
                best_w = W
                best_alpha = a
        self.W = best_w
        self.best_alpha = best_alpha
        return best_rmse

    @staticmethod
    def _predict_with_w(X: np.ndarray, dst_t: np.ndarray, W: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        X64 = np.concatenate([X.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1)
        pred_res = X64 @ W
        return (dst_t[:, None].astype(np.float64) + pred_res).astype(np.float32)

    def predict(self, X: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("LinearRidgeDstSW must be fit before predict.")
        return self._predict_with_w(X, dst_t, self.W)

    def num_parameters(self) -> int:
        return int(self.W.size) if self.W is not None else 0


class TemporalNodeEncoder(nn.Module):
    """Shared per-station temporal encoder mapping (B, L, N, F_in) -> (B, N, D)."""

    def __init__(self, in_dim: int, hidden_dim: int, encoder_type: str = "gru", dropout: float = 0.15):
        super().__init__()
        self.encoder_type = encoder_type
        self.hidden_dim = hidden_dim
        if encoder_type == "gru":
            self.in_proj = nn.Linear(in_dim, hidden_dim)
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
            self.out_proj = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif encoder_type == "tcn":
            # Causal 1D convolutions over L=12 hours
            self.conv1 = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=0)
            self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=0)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.drop = nn.Dropout(dropout)
            self.out_proj = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
        else:
            raise ValueError(f"Unknown temporal_encoder: {encoder_type}")

    def forward(self, x_node: torch.Tensor) -> torch.Tensor:
        # x_node: (B, L, N, F)
        B, L, N, F_in = x_node.shape
        x = x_node.permute(0, 2, 1, 3).reshape(B * N, L, F_in)  # (B*N, L, F)
        if self.encoder_type == "gru":
            h_in = F.gelu(self.in_proj(x))
            out_seq, h_last = self.gru(h_in)  # out_seq: (B*N, L, D), h_last: (1, B*N, D)
            h_mean = out_seq.mean(dim=1)
            h = self.out_proj(torch.cat([h_last.squeeze(0), h_mean], dim=-1))
        else:
            # Causal left-padding for kernel_size=3 -> pad left by 2
            xt = x.transpose(1, 2)  # (B*N, F, L)
            z = self.conv1(F.pad(xt, (2, 0)))
            z = F.gelu(self.norm1(z.transpose(1, 2))).transpose(1, 2)
            z = self.drop(z)
            z2 = self.conv2(F.pad(z, (2, 0)))
            z2 = F.gelu(self.norm2(z2.transpose(1, 2)))  # (B*N, L, D)
            h = self.out_proj(torch.cat([z2[:, -1, :], z2.mean(dim=1)], dim=-1))
        return h.view(B, N, self.hidden_dim)


class GlobalContextEncoder(nn.Module):
    """Encodes past 12h Dst + NASA solar wind & southward coupling (B, L, F_g) -> (B, D_g)."""

    def __init__(self, in_dim: int, global_dim: int, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, global_dim)
        self.gru = nn.GRU(global_dim, global_dim, num_layers=1, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.Linear(global_dim * 2, global_dim),
            nn.LayerNorm(global_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x_glob: torch.Tensor) -> torch.Tensor:
        h_in = F.gelu(self.in_proj(x_glob))
        out_seq, h_last = self.gru(h_in)
        return self.out_proj(torch.cat([h_last.squeeze(0), out_seq.mean(dim=1)], dim=-1))


class GraphInteractionLayer(nn.Module):
    """Nonlinear message-passing layer preserving spatial contrast and coherent co-variation."""

    def __init__(self, hidden_dim: int, use_interaction: bool = True, dropout: float = 0.15):
        super().__init__()
        self.use_interaction = use_interaction
        in_mult = 4 if use_interaction else 2
        self.fc1 = nn.Linear(hidden_dim * in_mult, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, a_norm: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D), a_norm: (B, N, N), node_mask: (B, N)
        m = torch.bmm(a_norm, h)  # Neighbor aggregated state
        if self.use_interaction:
            z = torch.cat([h, m, h - m, h * m], dim=-1)
        else:
            z = torch.cat([h, m], dim=-1)
        u = self.fc2(self.drop(F.gelu(self.fc1(z))))
        h_out = self.norm(h + self.drop(u))
        return h_out * node_mask.unsqueeze(-1)


class NonlinearMaskedReadout(nn.Module):
    """Non-degenerate masked graph readout: Attention + Max + Std (or Mean) pooling."""

    def __init__(self, hidden_dim: int, mode: str = "att_max_std", dropout: float = 0.15):
        super().__init__()
        self.mode = mode
        self.att_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D), node_mask: (B, N) in {0, 1}
        B, N, D = h.shape
        valid_bool = node_mask > 0.5                     # (B, N)
        has_any = valid_bool.any(dim=1, keepdim=True)    # (B, 1)

        # 1. Masked Attention Pooling
        logits = self.att_net(h).squeeze(-1)             # (B, N)
        logits = logits.masked_fill(~valid_bool, -1e9)
        # If no valid node in sample, softmax would be uniform over -1e9; multiply by valid mask after
        weights = torch.softmax(logits, dim=-1) * node_mask
        w_sum = weights.sum(dim=-1, keepdim=True)
        weights = torch.where(w_sum > 1e-8, weights / torch.clamp(w_sum, min=1e-8), torch.zeros_like(weights))
        p_att = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (B, D)

        # 2. Masked Max Pooling
        h_for_max = h.masked_fill(~valid_bool.unsqueeze(-1), -1e9)
        p_max = h_for_max.max(dim=1).values
        p_max = torch.where(has_any, p_max, torch.zeros_like(p_max))

        # 3. Masked Mean / Std Pooling
        cnt = torch.clamp(node_mask.sum(dim=1, keepdim=True), min=1.0)
        p_mean = (h * node_mask.unsqueeze(-1)).sum(dim=1) / cnt
        if self.mode == "att_max_std":
            diff2 = ((h - p_mean.unsqueeze(1)) ** 2) * node_mask.unsqueeze(-1)
            var = diff2.sum(dim=1) / cnt
            p_third = torch.sqrt(torch.clamp(var, min=0.0) + 1e-5) * has_any.to(h.dtype)
        elif self.mode == "att_max_mean":
            p_third = p_mean * has_any.to(h.dtype)
        else:
            raise ValueError(f"Unknown gnn_pooling mode: {self.mode}")

        out = self.proj(torch.cat([p_att, p_max, p_third], dim=-1))
        return out * has_any.to(h.dtype)


class DstARResidualHead(nn.Module):
    """Predicts Dst(t+1..3) = Dst(t) + AR_skip(dst_delta_hist) + head(features)."""

    def __init__(self, in_dim: int, history_hours: int, use_ar_skip: bool = True, dropout: float = 0.15):
        super().__init__()
        self.use_ar_skip = use_ar_skip
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.LayerNorm(in_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 3),
        )
        if use_ar_skip:
            self.ar_skip = nn.Linear(history_hours, 3, bias=True)
            nn.init.zeros_(self.ar_skip.weight)
            nn.init.zeros_(self.ar_skip.bias)

    def forward(self, feat: torch.Tensor, dst_t: torch.Tensor, dst_delta_hist: torch.Tensor) -> torch.Tensor:
        delta = self.mlp(feat)
        if self.use_ar_skip:
            delta = delta + self.ar_skip(dst_delta_hist)
        return dst_t.unsqueeze(-1) + delta


class MLPDstSW(nn.Module):
    """Neural MLP baseline using past 12h Dst + solar wind & southward coupling."""

    def __init__(self, glob_in_dim: int, cfg: ExperimentConfig):
        super().__init__()
        L = cfg.history_hours
        in_flat = L * glob_in_dim + 27  # matches tabular summaries
        h = cfg.hidden_dim * 2
        self.encoder = nn.Sequential(
            nn.Linear(in_flat, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.head = DstARResidualHead(h, L, use_ar_skip=cfg.use_ar_skip, dropout=cfg.dropout)

    def forward(
        self,
        x_glob: torch.Tensor,
        dst_t: torch.Tensor,
        dst_delta_hist: torch.Tensor,
    ) -> torch.Tensor:
        B, L, F_g = x_glob.shape
        cont = x_glob[:, :, :9]
        summary = torch.cat([cont.mean(dim=1), cont.min(dim=1).values, cont.max(dim=1).values], dim=-1)
        flat = torch.cat([x_glob.reshape(B, L * F_g), summary], dim=-1)
        feat = self.encoder(flat)
        return self.head(feat, dst_t, dst_delta_hist)


class NoGraphStationModel(nn.Module):
    """All-station temporal encoder (GRU/TCN) + per-node FFN + masked readout WITHOUT graph MP."""

    def __init__(self, node_in_dim: int, glob_in_dim: int, cfg: ExperimentConfig):
        super().__init__()
        D = cfg.hidden_dim
        self.node_enc = TemporalNodeEncoder(node_in_dim, D, encoder_type=cfg.temporal_encoder, dropout=cfg.dropout)
        self.node_ffn = nn.Sequential(
            nn.Linear(D, D * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D * 2, D),
            nn.LayerNorm(D),
        )
        self.readout = NonlinearMaskedReadout(D, mode=cfg.gnn_pooling, dropout=cfg.dropout)
        self.glob_enc = GlobalContextEncoder(glob_in_dim, cfg.global_dim, dropout=cfg.dropout)
        self.head = DstARResidualHead(
            D + cfg.global_dim, cfg.history_hours, use_ar_skip=cfg.use_ar_skip, dropout=cfg.dropout
        )

    def forward(
        self,
        x_node: torch.Tensor,
        x_glob: torch.Tensor,
        node_mask: torch.Tensor,
        dst_t: torch.Tensor,
        dst_delta_hist: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_enc(x_node) * node_mask.unsqueeze(-1)
        h = (h + self.node_ffn(h)) * node_mask.unsqueeze(-1)
        g_stat = self.readout(h, node_mask)
        g_glob = self.glob_enc(x_glob)
        return self.head(torch.cat([g_stat, g_glob], dim=-1), dst_t, dst_delta_hist)


class StationGNN(nn.Module):
    """Strictly controlled Station GNN shared identically across identity/static_geo/dynamic_perm/dynamic_obs."""

    def __init__(self, node_in_dim: int, glob_in_dim: int, cfg: ExperimentConfig):
        super().__init__()
        D = cfg.hidden_dim
        self.node_enc = TemporalNodeEncoder(node_in_dim, D, encoder_type=cfg.temporal_encoder, dropout=cfg.dropout)
        self.gnn_layers = nn.ModuleList(
            [
                GraphInteractionLayer(D, use_interaction=cfg.gnn_use_interaction, dropout=cfg.dropout)
                for _ in range(cfg.num_gnn_layers)
            ]
        )
        self.readout = NonlinearMaskedReadout(D, mode=cfg.gnn_pooling, dropout=cfg.dropout)
        self.glob_enc = GlobalContextEncoder(glob_in_dim, cfg.global_dim, dropout=cfg.dropout)
        self.head = DstARResidualHead(
            D + cfg.global_dim, cfg.history_hours, use_ar_skip=cfg.use_ar_skip, dropout=cfg.dropout
        )

    def forward(
        self,
        x_node: torch.Tensor,
        x_glob: torch.Tensor,
        a_norm: torch.Tensor,
        node_mask: torch.Tensor,
        dst_t: torch.Tensor,
        dst_delta_hist: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_enc(x_node) * node_mask.unsqueeze(-1)
        for layer in self.gnn_layers:
            h = layer(h, a_norm, node_mask)
        g_graph = self.readout(h, node_mask)
        g_glob = self.glob_enc(x_glob)
        return self.head(torch.cat([g_graph, g_glob], dim=-1), dst_t, dst_delta_hist)
