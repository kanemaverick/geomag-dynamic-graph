"""Causal 12-point delta-H graphs and tabular features."""
from types import SimpleNamespace
from typing import Tuple
import torch
import numpy as np
from .config import ExperimentConfig

def haversine_distance_km(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distance matrix (N, N) in km."""
    lat = np.deg2rad(lat_deg.astype(np.float64))
    lon = np.deg2rad(lon_deg.astype(np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
    return (6371.0 * c).astype(np.float32)


def build_static_geo_base(lat_deg: np.ndarray, lon_deg: np.ndarray, length_scale_km: float) -> np.ndarray:
    """Static geographic distance kernel A_qd (N, N) with zero diagonal and finite non-negative weights."""
    dist = haversine_distance_km(lat_deg, lon_deg)
    a_qd = np.exp(-dist / max(length_scale_km, 1.0)).astype(np.float32)
    np.fill_diagonal(a_qd, 0.0)
    a_qd = np.where(np.isfinite(a_qd), np.maximum(a_qd, 0.0), 0.0).astype(np.float32)
    return a_qd


def compute_dynamic_corr_adj_batch(
    h_windows: torch.Tensor,
    min_overlap: int = 10,
    corr_threshold: float = 0.7,
    threshold_mode: str = "hard",
    corr_power: float = 1.0,
    topk: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly non-negative, finite-masked pairwise Pearson r adjacency from 12-step delta-H windows.

    Args:
        h_windows: (B, L, N) float tensor (may contain NaNs), e.g., 12 delta-H values from 13 consecutive points [t-12..t].
        min_overlap: minimum mutually finite steps required for an edge (i, j) (default 10).
        corr_threshold: correlation cutoff (default 0.7).
        threshold_mode: "hard" keeps r where r >= threshold (0 otherwise); "soft" uses max(0, r - threshold).
        corr_power: exponent applied to positive correlation weights.
        topk: if > 0, retain top-k strongest positive neighbors per node (symmetrized).

    Returns:
        adj: (B, N, N) non-negative symmetric float32 tensor with zero diagonal, finite everywhere.
        node_valid: (B, N) float32 binary mask (1.0 if station has >= min_overlap finite steps in window).
    """
    B, L, N = h_windows.shape
    hw64 = h_windows.to(torch.float64)
    finite = torch.isfinite(hw64)  # (B, L, N)
    counts_node = finite.sum(dim=1)     # (B, N)
    node_valid = (counts_node >= min_overlap).to(torch.float32)

    # Center each station by its own finite mean inside the 12h window (strictly causal, invariant for Pearson r)
    m = finite.to(torch.float64)
    x_raw = torch.where(finite, hw64, torch.zeros_like(hw64))
    node_mean = x_raw.sum(dim=1, keepdim=True) / torch.clamp(counts_node.unsqueeze(1).to(torch.float64), min=1.0)
    x = torch.where(finite, hw64 - node_mean, torch.zeros_like(hw64))

    # Pairwise overlap counts: (B, N, N)
    n_ij = torch.einsum("bli,blj->bij", m, m)
    valid_pair = n_ij >= float(min_overlap)
    n_safe = torch.clamp(n_ij, min=1.0)

    # Pairwise sums over mutually valid indices in float64 (zero catastrophic cancellation)
    sum_i = torch.einsum("bli,blj->bij", x, m)
    sum_j = sum_i.transpose(1, 2)
    sum_i2 = torch.einsum("bli,blj->bij", x * x, m)
    sum_j2 = sum_i2.transpose(1, 2)
    sum_ij = torch.einsum("bli,blj->bij", x, x)

    cov = sum_ij - (sum_i * sum_j) / n_safe
    var_i = torch.clamp(sum_i2 - (sum_i * sum_i) / n_safe, min=0.0)
    var_j = torch.clamp(sum_j2 - (sum_j * sum_j) / n_safe, min=0.0)
    denom = torch.sqrt(var_i * var_j)

    ok_denom = valid_pair & (denom > 1e-6)
    corr = torch.where(ok_denom, cov / torch.clamp(denom, min=1e-6), torch.zeros_like(cov))
    corr = torch.clamp(corr, -1.0, 1.0).to(torch.float32)

    # Non-negative weights
    if threshold_mode == "hard":
        w = torch.where(corr >= corr_threshold, torch.clamp(corr, min=0.0), torch.zeros_like(corr))
    elif threshold_mode == "soft":
        w = torch.clamp(corr - corr_threshold, min=0.0)
    else:
        raise ValueError(f"Unknown graph_threshold_mode: {threshold_mode}")
    if corr_power != 1.0:
        w = torch.pow(w, corr_power)

    # Zero diagonal and non-finite safety
    eye = torch.eye(N, device=h_windows.device, dtype=torch.bool).unsqueeze(0)
    w = w.masked_fill(eye, 0.0)
    w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))

    # Mask by valid nodes
    pair_node_mask = node_valid.unsqueeze(2) * node_valid.unsqueeze(1)
    w = w * pair_node_mask

    if topk > 0 and topk < N - 1:
        vals, idx = torch.topk(w, k=topk, dim=-1)
        sparse = torch.zeros_like(w)
        sparse.scatter_(-1, idx, vals)
        # Symmetrize so P A P^T stays symmetric
        w = 0.5 * (sparse + sparse.transpose(1, 2))
        w = w.masked_fill(eye, 0.0)

    return w, node_valid


def permute_adj_only(
    adj: torch.Tensor,
    node_valid: torch.Tensor,
    sample_indices: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    """Compute P A P^T permuting ONLY graph edges among valid stations; node features stay untouched.

    Vectorized GPU/CPU implementation: preserves exact eigenvalues, degree multiset, sparsity,
    and valid-node mask of adj, deterministic per (seed, sample_index).
    """
    B, N, _ = adj.shape
    device = adj.device
    valid = node_valid > 0.5  # (B, N)

    n_ids = torch.arange(N, device=device, dtype=torch.int64).unsqueeze(0)  # (1, N)
    s_ids = sample_indices.to(device=device, dtype=torch.int64).unsqueeze(1)  # (B, 1)

    # Deterministic per-(seed, t_idx, node_id) hash in [0, 1)
    h = (s_ids * 2654435761 + n_ids * 2246822519 + int(seed) * 3266489917 + 1013904223) & 0x7FFFFFFF
    h = ((h ^ (h >> 15)) * 2246822519) & 0x7FFFFFFF
    scores = h.to(torch.float64) / float(0x7FFFFFFF)  # (B, N) in [0, 1)

    # Order original valid positions first, invalid positions last in original order
    n_f64 = n_ids.to(torch.float64).expand(B, N)
    orig_key = torch.where(valid, n_f64, float(N) + n_f64)
    rand_key = torch.where(valid, scores, float(N) + 10.0 + n_f64)

    order_orig = torch.argsort(orig_key, dim=1)  # (B, N)
    order_rand = torch.argsort(rand_key, dim=1)  # (B, N)

    perm_t = torch.empty((B, N), dtype=torch.int64, device=device)
    perm_t.scatter_(1, order_orig, order_rand)

    # Gather A[b, perm[b, i], perm[b, j]] == (P A P^T)[b, i, j]
    row_idx = perm_t.unsqueeze(2).expand(B, N, N)
    col_idx = perm_t.unsqueeze(1).expand(B, N, N)
    return adj.gather(1, row_idx).gather(2, col_idx)


def normalize_adj_batch(
    adj: torch.Tensor,
    node_valid: torch.Tensor,
    norm: str = "sym",
    self_loop: float = 1.0,
) -> torch.Tensor:
    """Normalize (B, N, N) non-negative adjacency with controlled self-loops and valid-node masking."""
    B, N, _ = adj.shape
    eye = torch.eye(N, device=adj.device, dtype=adj.dtype).unsqueeze(0)
    # Self-loop only on valid nodes so invalid nodes remain strictly 0
    a = adj + (self_loop * eye * node_valid.unsqueeze(2))
    deg = a.sum(dim=-1)  # (B, N)
    if norm == "sym":
        deg_inv_sqrt = torch.where(deg > 1e-8, torch.pow(deg, -0.5), torch.zeros_like(deg))
        a_norm = a * deg_inv_sqrt.unsqueeze(2) * deg_inv_sqrt.unsqueeze(1)
    elif norm == "row":
        deg_inv = torch.where(deg > 1e-8, 1.0 / deg, torch.zeros_like(deg))
        a_norm = a * deg_inv.unsqueeze(2)
    else:
        raise ValueError(f"Unknown graph_norm: {norm}")
    return torch.where(torch.isfinite(a_norm), a_norm, torch.zeros_like(a_norm))


def build_batch_adjacency(
    graph_mode: str,
    h_windows: torch.Tensor,
    static_geo_adj: torch.Tensor,
    sample_indices: torch.Tensor,
    cfg: ExperimentConfig,
    perm_seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build normalized adjacency A_tilde (B, N, N) and node_valid (B, N) for any graph mode."""
    adj_obs, node_valid = compute_dynamic_corr_adj_batch(
        h_windows=h_windows,
        min_overlap=cfg.graph_min_overlap,
        corr_threshold=cfg.graph_corr_threshold,
        threshold_mode=cfg.graph_threshold_mode,
        corr_power=cfg.graph_corr_power,
        topk=cfg.graph_topk,
    )
    if graph_mode == "identity":
        adj_raw = torch.zeros_like(adj_obs)
    elif graph_mode == "static_geo":
        pair_mask = node_valid.unsqueeze(2) * node_valid.unsqueeze(1)
        adj_raw = static_geo_adj.unsqueeze(0).to(h_windows.device) * pair_mask
    elif graph_mode == "dynamic_obs":
        adj_raw = adj_obs
    elif graph_mode == "dynamic_perm":
        adj_raw = permute_adj_only(adj_obs, node_valid, sample_indices, seed=perm_seed)
    else:
        raise ValueError(f"Unknown graph_mode: {graph_mode}")

    a_norm = normalize_adj_batch(adj_raw, node_valid, norm=cfg.graph_norm, self_loop=cfg.graph_self_loop)
    return a_norm, node_valid


def build_tabular_index_sw_features(
    data: SimpleNamespace,
    indices: np.ndarray,
    L: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build flattened Index + Solar Wind feature matrix for Linear Ridge baseline (strictly causal)."""
    n_samples = len(indices)
    F_g = data.global_features.shape[1]
    # Flattened 12h global features + 12h summary stats (mean, min, max of continuous channels)
    X_list = np.empty((n_samples, L * F_g + 27), dtype=np.float32)
    index_t = np.empty((n_samples,), dtype=np.float32)
    y_abs = np.empty((n_samples, 3), dtype=np.float32)
    for k, t in enumerate(indices):
        win = data.global_features[t - L + 1 : t + 1]  # (L, 14)
        cont = win[:, :9]
        summary = np.concatenate([cont.mean(axis=0), cont.min(axis=0), cont.max(axis=0)], axis=0)
        X_list[k, : L * F_g] = win.reshape(-1)
        X_list[k, L * F_g :] = summary
        index_t[k] = data.index[t]
        y_abs[k] = data.labels[t + np.array([1, 2, 3])]
    return X_list, index_t, y_abs
