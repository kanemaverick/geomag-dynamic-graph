"""Strictly causal window extraction, training-only standardization, and graph builders.

Causality contract:
- Forecast at issue time t_k uses ONLY observations in [t_{k-15}, ..., t_k].
- Node selection at t_k depends ONLY on stations observed at t_k with finite (MLT, MLAT)
  and >= 1 finite 1-min difference in [t_{k-14}, ..., t_k].
- Targets are SYM-H at t_k + 5, t_k + 10, t_k + 15 minutes (strictly 60s steps).
- NO t0, NO relative time, NO future length or future quality screening.
- All standardization statistics and median imputation fallbacks come strictly from TRAIN.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from .data_io import RawEventData

LOOKBACK_DIFFS = 15  # 15 one-minute differences using [k-15 .. k]
HORIZONS = (5, 10, 15)
MAX_NODES = 84
OMNI_SELECTED_IDX = (0, 3, 7, 5, 6)  # SYMH, BZ, FS(V), DynP(P), NP(n)
OMNI_SELECTED_NAMES = ("SYMH", "Bz", "V", "P", "n")
KNN_K = 6
DYN_MIN_COMMON = 12
DYN_R_THRESH = 0.7


@dataclass
class RawCausalWindow:
    """Unstandardized, strictly causal sample at issue time t_k."""

    event_id: int
    event_name: str
    split: str
    year: int
    k_idx: int
    utc: datetime
    active_stations: List[str]  # length N_active <= MAX_NODES
    # Station raw 1-min diffs (N_active, 15, 3) for [dN, dE, dZ], NaN where missing
    node_diffs_raw: np.ndarray
    # Station diff validity mask (N_active, 15) in {0.0, 1.0}
    node_diff_mask: np.ndarray
    # Station coordinates at t_k: (N_active,) MLT in [0, 24], MLAT in deg
    node_mlt: np.ndarray
    node_mlat: np.ndarray
    # Global raw values over 16 minutes [k-15 .. k]: shape (16, 5) for [SYMH, Bz, V, P, n]
    global_raw_16: np.ndarray
    # Anchor SYM-H(t_k)
    symh_t: float
    # Targets [SYMH(t+5), SYMH(t+10), SYMH(t+15)]
    targets: np.ndarray


@dataclass
class CausalScaler:
    """Statistics fitted STRICTLY on training windows."""

    node_diff_mean: np.ndarray  # (3,)
    node_diff_std: np.ndarray  # (3,)
    mlat_mean: float
    mlat_std: float
    global_median: np.ndarray  # (5,)
    global_level_mean: np.ndarray  # (5,)
    global_level_std: np.ndarray  # (5,)
    global_diff_mean: np.ndarray  # (5,)
    global_diff_std: np.ndarray  # (5,)
    magknn_theta0: float  # median kNN spherical angle (radians) on train

    def to_dict(self) -> Dict[str, object]:
        return {
            "node_diff_mean": self.node_diff_mean.tolist(),
            "node_diff_std": self.node_diff_std.tolist(),
            "mlat_mean": float(self.mlat_mean),
            "mlat_std": float(self.mlat_std),
            "global_median": self.global_median.tolist(),
            "global_level_mean": self.global_level_mean.tolist(),
            "global_level_std": self.global_level_std.tolist(),
            "global_diff_mean": self.global_diff_mean.tolist(),
            "global_diff_std": self.global_diff_std.tolist(),
            "magknn_theta0": float(self.magknn_theta0),
        }


def spherical_angle_matrix(mlt_hours: np.ndarray, mlat_deg: np.ndarray) -> np.ndarray:
    """Compute pairwise central angle (radians) on unit sphere in current (MLAT, MLT) coords.

    lambda_i = deg2rad(MLAT_i), phi_i = 2*pi * MLT_i / 24.
    theta_ij = arccos(clip(sin(lam_i)sin(lam_j) + cos(lam_i)cos(lam_j)cos(phi_i - phi_j), -1, 1)).
    """
    lam = np.deg2rad(mlat_deg.astype(np.float64))
    phi = (2.0 * np.pi / 24.0) * mlt_hours.astype(np.float64)
    sin_l = np.sin(lam)
    cos_l = np.cos(lam)
    cos_dphi = np.cos(phi[:, None] - phi[None, :])
    cos_theta = sin_l[:, None] * sin_l[None, :] + (cos_l[:, None] * cos_l[None, :]) * cos_dphi
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    np.fill_diagonal(theta, 0.0)
    return theta


def extract_causal_window(
    event: RawEventData, k: int, max_nodes: int = MAX_NODES
) -> Optional[RawCausalWindow]:
    """Extract a single strictly causal window at issue time index k.

    Uses ONLY event.timestamps[k-15 : k+1], event.gm_records[k-15 : k+1],
    and event.omni_array[k-15 : k+1] for inputs/nodes/graphs.
    Targets use event.omni_array[k + h, 0] for h in (5, 10, 15).
    """
    L = len(event.timestamps)
    max_h = max(HORIZONS)
    if k < LOOKBACK_DIFFS or k + max_h >= L:
        return None

    # Verify strict 1-minute continuity across [k-15 .. k+15]
    ts_slice = event.timestamps[k - LOOKBACK_DIFFS : k + max_h + 1]
    for a, b in zip(ts_slice, ts_slice[1:]):
        if int((b - a).total_seconds()) != 60:
            return None

    # Strictly causal slices up to k inclusive
    gm_win = event.gm_records[k - LOOKBACK_DIFFS : k + 1]  # length 16
    omni_win = event.omni_array[k - LOOKBACK_DIFFS : k + 1, :][:, OMNI_SELECTED_IDX].copy()

    symh_t = float(omni_win[-1, 0])
    targets = np.array([event.omni_array[k + h, 0] for h in HORIZONS], dtype=np.float64)
    if not np.isfinite(symh_t) or not np.all(np.isfinite(targets)):
        return None

    # Causal node selection: stations present at issue time t_k with finite MLT/MLAT
    # AND at least 1 finite 1-min (dN, dE, dZ) difference in [k-14 .. k].
    gm_at_t = gm_win[-1]
    candidate_stids = sorted(gm_at_t.keys())

    active_stids: List[str] = []
    diffs_list: List[np.ndarray] = []
    masks_list: List[np.ndarray] = []
    mlt_list: List[float] = []
    mlat_list: List[float] = []

    for stid in candidate_stids:
        vals_t = gm_at_t[stid]
        mlt_t, mlat_t = float(vals_t[3]), float(vals_t[4])
        if not (np.isfinite(mlt_t) and np.isfinite(mlat_t)):
            continue
        dn_e_z = np.full((LOOKBACK_DIFFS, 3), np.nan, dtype=np.float64)
        vmask = np.zeros(LOOKBACK_DIFFS, dtype=np.float64)
        for step in range(LOOKBACK_DIFFS):
            rec_prev = gm_win[step].get(stid)
            rec_curr = gm_win[step + 1].get(stid)
            if rec_prev is not None and rec_curr is not None:
                v0 = rec_prev[:3]
                v1 = rec_curr[:3]
                if np.all(np.isfinite(v0)) and np.all(np.isfinite(v1)):
                    dn_e_z[step] = v1 - v0
                    vmask[step] = 1.0
        if vmask.sum() >= 1.0:
            active_stids.append(stid)
            diffs_list.append(dn_e_z)
            masks_list.append(vmask)
            mlt_list.append(mlt_t)
            mlat_list.append(mlat_t)
            if len(active_stids) >= max_nodes:
                break

    if not active_stids:
        return None

    return RawCausalWindow(
        event_id=event.event_id,
        event_name=event.event_name,
        split=event.split,
        year=event.year,
        k_idx=k,
        utc=event.timestamps[k],
        active_stations=active_stids,
        node_diffs_raw=np.stack(diffs_list, axis=0),
        node_diff_mask=np.stack(masks_list, axis=0),
        node_mlt=np.array(mlt_list, dtype=np.float64),
        node_mlat=np.array(mlat_list, dtype=np.float64),
        global_raw_16=omni_win,
        symh_t=symh_t,
        targets=targets,
    )


def build_raw_windows(events: List[RawEventData]) -> List[RawCausalWindow]:
    windows: List[RawCausalWindow] = []
    for ev in events:
        for k in range(LOOKBACK_DIFFS, len(ev.timestamps) - max(HORIZONS)):
            w = extract_causal_window(ev, k)
            if w is not None:
                windows.append(w)
    return windows


def _causal_impute_global_16(global_raw_16: np.ndarray, train_median: np.ndarray) -> np.ndarray:
    """Strictly causal forward-fill within [k-15 .. k], fallback to training median."""
    imp = global_raw_16.copy()
    T, C = imp.shape
    for c in range(C):
        last_val = float(train_median[c])
        for t in range(T):
            if np.isfinite(imp[t, c]):
                last_val = float(imp[t, c])
            else:
                imp[t, c] = last_val
    return imp


def fit_causal_scaler(train_windows: List[RawCausalWindow]) -> CausalScaler:
    """Fit all standardization parameters and medians STRICTLY on training windows."""
    if not train_windows:
        raise ValueError("Cannot fit scaler on empty train_windows.")

    # 1. Node diffs mean/std over valid entries
    valid_diffs = []
    all_mlat = []
    knn_angles = []
    for w in train_windows:
        m = w.node_diff_mask > 0.5
        valid_diffs.append(w.node_diffs_raw[m])  # (n_valid, 3)
        all_mlat.append(w.node_mlat)
        n_act = len(w.active_stations)
        if n_act > 1:
            theta = spherical_angle_matrix(w.node_mlt, w.node_mlat)
            k_eff = min(KNN_K, n_act - 1)
            np.fill_diagonal(theta, np.inf)
            part = np.partition(theta, k_eff - 1, axis=1)[:, :k_eff]
            knn_angles.append(part.reshape(-1))

    valid_diffs_cat = np.concatenate(valid_diffs, axis=0)
    node_diff_mean = valid_diffs_cat.mean(axis=0)
    node_diff_std = np.maximum(valid_diffs_cat.std(axis=0), 1e-6)

    mlat_cat = np.concatenate(all_mlat, axis=0)
    mlat_mean = float(mlat_cat.mean())
    mlat_std = float(max(mlat_cat.std(), 1e-6))

    theta0 = float(np.median(np.concatenate(knn_angles, axis=0)))
    theta0 = max(theta0, 1e-4)

    # 2. Global medians strictly on training raw finite observations
    raw_g = np.stack([w.global_raw_16 for w in train_windows], axis=0)  # (M, 16, 5)
    global_median = np.zeros(5, dtype=np.float64)
    for c in range(5):
        vals = raw_g[:, :, c]
        fin = vals[np.isfinite(vals)]
        global_median[c] = float(np.median(fin)) if fin.size > 0 else 0.0

    # 3. Global level mean/std on causally imputed last 15 steps [k-14 .. k]
    imp_levels = []
    raw_g_diffs = [[] for _ in range(5)]
    for w in train_windows:
        imp = _causal_impute_global_16(w.global_raw_16, global_median)
        imp_levels.append(imp[1:, :])  # (15, 5)
        for c in range(5):
            v0 = w.global_raw_16[:-1, c]
            v1 = w.global_raw_16[1:, c]
            ok = np.isfinite(v0) & np.isfinite(v1)
            if ok.any():
                raw_g_diffs[c].append(v1[ok] - v0[ok])

    imp_levels_cat = np.concatenate(imp_levels, axis=0)  # (M*15, 5)
    global_level_mean = imp_levels_cat.mean(axis=0)
    global_level_std = np.maximum(imp_levels_cat.std(axis=0), 1e-6)

    global_diff_mean = np.zeros(5, dtype=np.float64)
    global_diff_std = np.ones(5, dtype=np.float64)
    for c in range(5):
        if raw_g_diffs[c]:
            arr = np.concatenate(raw_g_diffs[c], axis=0)
            global_diff_mean[c] = float(arr.mean())
            global_diff_std[c] = float(max(arr.std(), 1e-6))

    return CausalScaler(
        node_diff_mean=node_diff_mean,
        node_diff_std=node_diff_std,
        mlat_mean=mlat_mean,
        mlat_std=mlat_std,
        global_median=global_median,
        global_level_mean=global_level_mean,
        global_level_std=global_level_std,
        global_diff_mean=global_diff_mean,
        global_diff_std=global_diff_std,
        magknn_theta0=theta0,
    )


def row_normalize_with_self_loop(W: np.ndarray, n_active: int, max_nodes: int = MAX_NODES) -> np.ndarray:
    """Compute A_tilde = D_hat^{-1} (W + I_active) on active nodes, 0 on padded nodes."""
    A = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    if n_active <= 0:
        return A
    sub = W[:n_active, :n_active].astype(np.float64).copy()
    np.fill_diagonal(sub, 0.0)
    sub = np.maximum(sub, 0.0)
    sub_with_self = sub + np.eye(n_active, dtype=np.float64)
    row_sum = sub_with_self.sum(axis=1, keepdims=True)
    A[:n_active, :n_active] = (sub_with_self / np.maximum(row_sum, 1e-12)).astype(np.float32)
    return A


def compute_dynamic_corr_weights(
    dn_raw: np.ndarray,
    dn_mask: np.ndarray,
    min_common: int = DYN_MIN_COMMON,
    r_thresh: float = DYN_R_THRESH,
) -> np.ndarray:
    """Exact vectorized pairwise masked Pearson r on 15-min dN.

    Edge weight W_ij = r_ij if common_valid >= min_common and r_ij >= r_thresh, else 0.0.
    Diagonal is 0.0.
    """
    N, T = dn_raw.shape
    M = (dn_mask > 0.5).astype(np.float64)
    X = np.where(M > 0.5, dn_raw.astype(np.float64), 0.0)
    X2 = X * X

    # Pairwise common count C_ij = sum_t M_it M_jt (einsum avoids macOS Accelerate matmul spurious warnings)
    C = np.einsum("it,jt->ij", M, M)  # (N, N)
    # Pairwise sum of X_i over common mask: Sx_ij = sum_t X_it M_jt
    Sx = np.einsum("it,jt->ij", X, M)  # (N, N)
    Sy = Sx.T
    Sxx = np.einsum("it,jt->ij", X2, M)  # (N, N)
    Syy = Sxx.T
    Sxy = np.einsum("it,jt->ij", X, X)  # (N, N)

    valid_pairs = C >= float(min_common)
    C_safe = np.where(valid_pairs, C, 1.0)
    cov = Sxy - (Sx * Sy) / C_safe
    var_x = np.maximum(Sxx - (Sx * Sx) / C_safe, 0.0)
    var_y = np.maximum(Syy - (Sy * Sy) / C_safe, 0.0)
    denom = np.sqrt(var_x * var_y)

    # Guard against zero-variance series (std < 1e-12 -> var < 1e-24 * C)
    ok = valid_pairs & (var_x > 1e-24 * C_safe) & (var_y > 1e-24 * C_safe) & (denom > 1e-24)
    r = np.zeros((N, N), dtype=np.float64)
    r[ok] = cov[ok] / denom[ok]
    r = np.clip(r, -1.0, 1.0)

    W = np.where(ok & (r >= r_thresh), r, 0.0)
    np.fill_diagonal(W, 0.0)
    # Enforce exact symmetry
    W = 0.5 * (W + W.T)
    return W


def compute_magknn_weights(
    mlt_hours: np.ndarray,
    mlat_deg: np.ndarray,
    theta0: float,
    k: int = KNN_K,
) -> np.ndarray:
    """Symmetric K-NN in current spherical magnetic coordinates (MLAT, MLT) at t_k."""
    N = len(mlt_hours)
    W = np.zeros((N, N), dtype=np.float64)
    if N <= 1:
        return W
    theta = spherical_angle_matrix(mlt_hours, mlat_deg)
    k_eff = min(k, N - 1)
    theta_masked = theta.copy()
    np.fill_diagonal(theta_masked, np.inf)
    # Deterministic tie-breaking via argsort(kind='mergesort')
    nn_idx = np.argsort(theta_masked, axis=1, kind="mergesort")[:, :k_eff]
    adj_mask = np.zeros((N, N), dtype=bool)
    rows = np.repeat(np.arange(N), k_eff)
    adj_mask[rows, nn_idx.reshape(-1)] = True
    adj_mask = adj_mask | adj_mask.T
    np.fill_diagonal(adj_mask, False)
    W[adj_mask] = np.exp(-theta[adj_mask] / max(theta0, 1e-6))
    return W


def permute_active_weights(W_active: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Compute P W P^T on active nodes only."""
    return W_active[np.ix_(perm, perm)]


def encode_window_tensors(
    w: RawCausalWindow,
    scaler: CausalScaler,
    max_nodes: int = MAX_NODES,
) -> Dict[str, np.ndarray]:
    """Convert one RawCausalWindow into padded standardized feature tensors + base graphs.

    Returns dict with:
      node_seq: (MAX_NODES, 15, 4) -> [dN_std, dE_std, dZ_std, valid_mask]
      node_coord: (MAX_NODES, 4) -> [sin(MLT), cos(MLT), mlat_std, valid_frac]
      node_mask: (MAX_NODES,) -> 1.0 active, 0.0 padded
      global_seq: (15, 15) -> [5 levels_std, 5 diffs_std, 5 obs_masks]
      symh_t: scalar float32
      targets: (3,) float32
      W_dynamic: (MAX_NODES, MAX_NODES) float32 raw symmetric edge weights (no self-loop)
      A_identity: (MAX_NODES, MAX_NODES) float32
      A_magknn: (MAX_NODES, MAX_NODES) float32
      A_dynamic: (MAX_NODES, MAX_NODES) float32
      n_active: int
      n_edges_dynamic: int
      n_edges_magknn: int
    """
    n_act = len(w.active_stations)

    # Node sequence features (MAX_NODES, 15, 4)
    node_seq = np.zeros((max_nodes, LOOKBACK_DIFFS, 4), dtype=np.float32)
    valid_m = w.node_diff_mask > 0.5
    diffs_std = np.where(
        valid_m[:, :, None],
        (w.node_diffs_raw - scaler.node_diff_mean[None, None, :]) / scaler.node_diff_std[None, None, :],
        0.0,
    )
    node_seq[:n_act, :, :3] = diffs_std.astype(np.float32)
    node_seq[:n_act, :, 3] = w.node_diff_mask.astype(np.float32)

    # Node spatial/quality features (MAX_NODES, 4)
    node_coord = np.zeros((max_nodes, 4), dtype=np.float32)
    phi = (2.0 * np.pi / 24.0) * w.node_mlt
    node_coord[:n_act, 0] = np.sin(phi).astype(np.float32)
    node_coord[:n_act, 1] = np.cos(phi).astype(np.float32)
    node_coord[:n_act, 2] = ((w.node_mlat - scaler.mlat_mean) / scaler.mlat_std).astype(np.float32)
    node_coord[:n_act, 3] = (w.node_diff_mask.mean(axis=1)).astype(np.float32)

    node_mask = np.zeros((max_nodes,), dtype=np.float32)
    node_mask[:n_act] = 1.0

    # Global sequence features (15, 15)
    imp = _causal_impute_global_16(w.global_raw_16, scaler.global_median)
    levels_std = (imp[1:, :] - scaler.global_level_mean[None, :]) / scaler.global_level_std[None, :]
    obs_mask = np.isfinite(w.global_raw_16[1:, :]).astype(np.float64)
    both_fin = np.isfinite(w.global_raw_16[:-1, :]) & np.isfinite(w.global_raw_16[1:, :])
    g_diffs_raw = np.where(both_fin, w.global_raw_16[1:, :] - w.global_raw_16[:-1, :], 0.0)
    g_diffs_std = np.where(
        both_fin,
        (g_diffs_raw - scaler.global_diff_mean[None, :]) / scaler.global_diff_std[None, :],
        0.0,
    )
    global_seq = np.concatenate([levels_std, g_diffs_std, obs_mask], axis=1).astype(np.float32)

    # Graphs
    W_id_act = np.zeros((n_act, n_act), dtype=np.float64)
    W_knn_act = compute_magknn_weights(w.node_mlt, w.node_mlat, scaler.magknn_theta0, k=KNN_K)
    W_dyn_act = compute_dynamic_corr_weights(
        w.node_diffs_raw[:, :, 0], w.node_diff_mask, min_common=DYN_MIN_COMMON, r_thresh=DYN_R_THRESH
    )

    W_dyn_pad = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    W_dyn_pad[:n_act, :n_act] = W_dyn_act.astype(np.float32)

    A_identity = row_normalize_with_self_loop(W_id_act, n_act, max_nodes)
    A_magknn = row_normalize_with_self_loop(W_knn_act, n_act, max_nodes)
    A_dynamic = row_normalize_with_self_loop(W_dyn_act, n_act, max_nodes)

    n_edges_dyn = int((W_dyn_act > 0.0).sum() // 2)
    n_edges_knn = int((W_knn_act > 0.0).sum() // 2)

    return {
        "node_seq": node_seq,
        "node_coord": node_coord,
        "node_mask": node_mask,
        "global_seq": global_seq,
        "symh_t": np.float32(w.symh_t),
        "targets": w.targets.astype(np.float32),
        "W_dynamic": W_dyn_pad,
        "A_identity": A_identity,
        "A_magknn": A_magknn,
        "A_dynamic": A_dynamic,
        "n_active": n_act,
        "n_edges_dynamic": n_edges_dyn,
        "n_edges_magknn": n_edges_knn,
    }


def build_shuffled_adjacency_batch(
    W_dynamic_batch: np.ndarray,
    n_active_list: List[int],
    event_ids: List[int],
    k_indices: List[int],
    seed: int,
    max_nodes: int = MAX_NODES,
) -> np.ndarray:
    """Build deterministic-per-seed P A P^T adjacency matrices over active nodes only."""
    M = len(n_active_list)
    A_shuf = np.zeros((M, max_nodes, max_nodes), dtype=np.float32)
    for idx in range(M):
        n_act = n_active_list[idx]
        # Deterministic sample-specific seed tied to training seed
        sample_seed = (seed * 1_000_003 + event_ids[idx] * 1009 + k_indices[idx] * 37) % (2**32 - 1)
        rng = np.random.default_rng(sample_seed)
        perm = rng.permutation(n_act)
        W_act = W_dynamic_batch[idx, :n_act, :n_act].astype(np.float64)
        W_p = permute_active_weights(W_act, perm)
        A_shuf[idx] = row_normalize_with_self_loop(W_p, n_act, max_nodes)
    return A_shuf
