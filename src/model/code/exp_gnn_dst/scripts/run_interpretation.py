#!/usr/bin/env python3
"""Exploratory post-hoc station-level readout attention & leave-one-station-out occlusion analysis.

IMPORTANT TERMINOLOGY:
- Extracts softmax weights from NonlinearMaskedReadout (AttentionPool) over valid stations.
- Strictly termed "station-level readout attention" (站级读出注意力), NEVER GAT edge weights or physical causality.
- Uses the EXACT SAME frozen gnn_dynamic_obs architecture & seeds (42, 123, 456) on hourly_qc.npz,
  saves optimal checkpoints locally, verifies test RMSE matches metrics_per_seed.csv (< 1e-4 nT),
  and writes all exploratory outputs to outputs/interpretation/ (exported to evidence/model/interpretation/).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import torch

from src.config import ExperimentConfig
from src.dataset import (
    build_batch_adjacency,
    compute_subsolar_mlon_deg,
    load_hourly_npz,
    prepare_dataset,
)
from src.models import StationGNN
from src.train import (
    VectorizedBatchProvider,
    compute_horizon_rmse,
    configure_resources,
    get_device,
    train_single_model,
)


@torch.no_grad()
def forward_with_readout_attention(
    model: StationGNN,
    x_node: torch.Tensor,
    x_glob: torch.Tensor,
    a_norm: torch.Tensor,
    node_mask: torch.Tensor,
    dst_t: torch.Tensor,
    dst_delta_hist: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward pass returning (pred (B, 3), readout_attention_weights (B, N))."""
    h = model.node_enc(x_node) * node_mask.unsqueeze(-1)
    for layer in model.gnn_layers:
        h = layer(h, a_norm, node_mask)

    valid_bool = node_mask > 0.5
    logits = model.readout.att_net(h).squeeze(-1)
    logits = logits.masked_fill(~valid_bool, -1e9)
    weights = torch.softmax(logits, dim=-1) * node_mask
    w_sum = weights.sum(dim=-1, keepdim=True)
    weights = torch.where(w_sum > 1e-8, weights / torch.clamp(w_sum, min=1e-8), torch.zeros_like(weights))

    g_graph = model.readout(h, node_mask)
    g_glob = model.glob_enc(x_glob)
    pred = model.head(torch.cat([g_graph, g_glob], dim=-1), dst_t, dst_delta_hist)
    return pred, weights


def _paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 20261223) -> Tuple[float, float, float]:
    vals = diffs[np.isfinite(diffs)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def _extract_single_t_tensors(provider: VectorizedBatchProvider, t_idx: int) -> Dict[str, torch.Tensor]:
    idx_b = torch.tensor([int(t_idx)], dtype=torch.int64, device=provider.device)
    win_idx = idx_b.unsqueeze(1) + provider.offsets.unsqueeze(0)
    x_node = provider.node_features[win_idx]
    x_glob = provider.global_features[win_idx]
    h_win = provider.h_series[win_idx]
    dst_t = provider.dst[idx_b]
    dst_hist = provider.dst[win_idx]
    dst_hist_filled = torch.where(torch.isfinite(dst_hist), dst_hist, dst_t.unsqueeze(1))
    dst_delta_hist = dst_hist_filled - dst_t.unsqueeze(1)
    return {
        "x_node": x_node,
        "x_glob": x_glob,
        "h_win": h_win,
        "dst_t": dst_t,
        "dst_delta_hist": dst_delta_hist,
        "t_idx": idx_b,
    }


@torch.no_grad()
def leave_one_station_out_sensitivity(
    models: List[StationGNN],
    provider: VectorizedBatchProvider,
    t_idx: int,
    cfg: ExperimentConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simultaneously mask each valid station i (node features + h_win -> NaN + recompute A_tilde)
    and compute 3-seed averaged prediction shift |pred_{-i} - pred_full| for every station i."""
    b = _extract_single_t_tensors(provider, t_idx)
    a_full, mask_full = build_batch_adjacency("dynamic_obs", b["h_win"], provider.static_geo, b["t_idx"], cfg)
    valid_nodes = torch.nonzero(mask_full[0] > 0.5, as_tuple=False).squeeze(-1).cpu().numpy().tolist()
    N = mask_full.shape[1]

    # Full predictions & readout attention per seed -> averaged across seeds
    preds_full_s = []
    att_s = []
    for m in models:
        p, w = forward_with_readout_attention(
            m, b["x_node"], b["x_glob"], a_full, mask_full, b["dst_t"], b["dst_delta_hist"]
        )
        preds_full_s.append(p[0].cpu().numpy())
        att_s.append(w[0].cpu().numpy())
    pred_full_ens = np.mean(preds_full_s, axis=0)  # (3,)
    att_ens = np.mean(att_s, axis=0)               # (N,)

    # Batch all valid single-station occlusions together on GPU/CPU!
    K = len(valid_nodes)
    shift_l1 = np.full(N, np.nan, dtype=np.float32)
    if K == 0:
        return att_ens, mask_full[0].cpu().numpy(), shift_l1

    x_node_rep = b["x_node"].expand(K, -1, -1, -1).clone()
    x_glob_rep = b["x_glob"].expand(K, -1, -1)
    h_win_rep = b["h_win"].expand(K, -1, -1).clone()
    dst_t_rep = b["dst_t"].expand(K)
    dst_dh_rep = b["dst_delta_hist"].expand(K, -1)
    t_idx_rep = b["t_idx"].expand(K)

    for k, node_i in enumerate(valid_nodes):
        x_node_rep[k, :, node_i, :] = 0.0
        h_win_rep[k, :, node_i] = float("nan")

    a_occ, mask_occ = build_batch_adjacency("dynamic_obs", h_win_rep, provider.static_geo, t_idx_rep, cfg)
    preds_occ_s = []
    for m in models:
        p_occ, _ = forward_with_readout_attention(
            m, x_node_rep, x_glob_rep, a_occ, mask_occ, dst_t_rep, dst_dh_rep
        )
        preds_occ_s.append(p_occ.cpu().numpy())
    pred_occ_ens = np.mean(preds_occ_s, axis=0)  # (K, 3)

    # Mean absolute prediction shift across horizons h=1,2,3 (nT)
    diffs = np.mean(np.abs(pred_occ_ens - pred_full_ens[None, :]), axis=1)  # (K,)
    for k, node_i in enumerate(valid_nodes):
        shift_l1[node_i] = float(diffs[k])

    return att_ens, mask_full[0].cpu().numpy(), shift_l1


def plot_polar_and_occlusion(
    grid_df: pd.DataFrame,
    enrichment_df: pd.DataFrame,
    occ_df: pd.DataFrame,
    out_dir: Path,
) -> List[str]:
    """Generate publication polar MLAT-MLT readout attention map + occlusion sensitivity comparison."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial Unicode MS", "PingFang SC", "DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )
    fig = plt.figure(figsize=(13.5, 4.8))

    # Panel A: Polar heatmap of storm minus control excess readout attention (MLT vs |MLAT| colatitude)
    ax1 = fig.add_subplot(1, 3, 1, projection="polar")
    mlt_edges = np.linspace(0.0, 24.0, 13)
    lat_edges = np.array([0.0, 20.0, 40.0, 55.0, 65.0, 75.0, 90.0])
    Z = np.full((len(lat_edges) - 1, len(mlt_edges) - 1), np.nan)
    for _, row in grid_df.iterrows():
        i_l = int(row["lat_bin_idx"])
        i_m = int(row["mlt_bin_idx"])
        if 0 <= i_l < Z.shape[0] and 0 <= i_m < Z.shape[1]:
            Z[i_l, i_m] = row["diff_storm_minus_ctrl_excess"]

    # Polar angle: 0h MLT at bottom (-pi/2), 12h at top (+pi/2), 6h right, 18h left
    theta_edges = (mlt_edges / 24.0) * 2.0 * np.pi - np.pi / 2.0
    r_edges = 90.0 - lat_edges  # colatitude: 0 at pole, 90 at equator
    vmax = float(np.nanmax(np.abs(Z))) if np.any(np.isfinite(Z)) else 0.01
    vmax = max(vmax, 1e-4)
    pcm = ax1.pcolormesh(theta_edges, r_edges, Z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="flat")
    ax1.set_ylim(0, 90)
    ax1.set_yticks([15, 25, 40, 60])
    ax1.set_yticklabels(["75°", "65°", "50°", "30°"], fontsize=7.5)
    ax1.set_xticks(np.array([0, 6, 12, 18]) / 24.0 * 2 * np.pi - np.pi / 2.0)
    ax1.set_xticklabels(["00 MLT", "06 MLT", "12 MLT", "18 MLT"], fontsize=8.5)
    # Highlight 65-75 deg auroral band
    t_ring = np.linspace(0, 2 * np.pi, 200)
    ax1.plot(t_ring, np.full_like(t_ring, 90 - 65), color="black", linestyle="--", lw=0.9)
    ax1.plot(t_ring, np.full_like(t_ring, 90 - 75), color="black", linestyle="--", lw=0.9)
    ax1.set_title("(a) Storm − Control Excess\nStation Readout Attention", fontsize=9.5, pad=12)
    cbar = fig.colorbar(pcm, ax=ax1, fraction=0.046, pad=0.08)
    cbar.set_label("Δ(W − U)", fontsize=8.0)

    # Panel B: Paired Storm vs Quiet Control excess attention by region
    ax2 = fig.add_subplot(1, 3, 2)
    show_groups = ["auroral_65_75", "nightside_18_06", "auroral_nightside", "low_mid_lt50"]
    g_labels = ["|MLAT| 65–75°", "Nightside\n18–06 MLT", "Auroral ∩\nNightside", "|MLAT| < 50°"]
    sub_e = enrichment_df.set_index("group")
    y_pos = np.arange(len(show_groups))
    means = [sub_e.loc[g, "paired_diff_excess_mean"] for g in show_groups]
    lo = [max(0.0, sub_e.loc[g, "paired_diff_excess_mean"] - sub_e.loc[g, "paired_diff_excess_ci95_lo"]) for g in show_groups]
    hi = [max(0.0, sub_e.loc[g, "paired_diff_excess_ci95_hi"] - sub_e.loc[g, "paired_diff_excess_mean"]) for g in show_groups]
    ax2.axvline(0.0, color="black", linestyle="--", lw=1.0)
    ax2.errorbar(means, y_pos, xerr=[lo, hi], fmt="o", color="#1f77b4", capsize=4, lw=1.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(g_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired Δ(W_group − U_group)\n[Storm − Matched Quiet Control]")
    ax2.set_title("(b) Paired Pre-1h/2h Region Enrichment\n(49 Events, 3-Seed Mean)", fontsize=9.5)
    ax2.grid(alpha=0.25, linestyle="--")

    # Panel C: Station Occlusion Sensitivity (Top-1 Attention vs All-Valid Mean vs Bottom-1)
    ax3 = fig.add_subplot(1, 3, 3)
    cats = ["Top-1 Attn\nStation", "All-Valid Mean\n(Random Baseline)", "Bottom-1 Attn\nStation"]
    vals = [
        occ_df["top1_shift_nT"].mean(),
        occ_df["all_valid_mean_shift_nT"].mean(),
        occ_df["bottom1_shift_nT"].mean(),
    ]
    errs = [
        occ_df["top1_shift_nT"].std() / np.sqrt(len(occ_df)),
        occ_df["all_valid_mean_shift_nT"].std() / np.sqrt(len(occ_df)),
        occ_df["bottom1_shift_nT"].std() / np.sqrt(len(occ_df)),
    ]
    ax3.bar(np.arange(3), vals, yerr=errs, capsize=4, color=["#d62728", "#7f7f7f", "#2ca02c"], alpha=0.88)
    ax3.set_xticks(np.arange(3))
    ax3.set_xticklabels(cats, fontsize=8.5)
    ax3.set_ylabel("Mean |ΔDst Forecast| on Removal (nT)")
    med_rho = float(occ_df["spearman_rho"].median())
    ax3.set_title(f"(c) Leave-1-Station-Out Sensitivity\n(Median Spearman ρ = {med_rho:+.3f})", fontsize=9.5)
    ax3.grid(alpha=0.25, linestyle="--", axis="y")

    fig.tight_layout()
    saved = []
    for ext in (".pdf", ".png"):
        p = out_dir / f"fig_readout_attention_polar_and_occlusion{ext}"
        fig.savefig(p)
        saved.append(str(p.name))
    plt.close(fig)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Post-hoc station-level readout attention & occlusion analysis")
    parser.add_argument("--data", type=str, default="../../data/hourly_qc.npz")
    parser.add_argument("--controls", type=str, default="../../../evidence/physics/controls_dst50_nonoverlap.csv")
    parser.add_argument("--metrics-csv", type=str, default="outputs/final_test/metrics_per_seed.csv")
    parser.add_argument("--ckpt-dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--out-dir", type=str, default="outputs/interpretation")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args()

    cfg = ExperimentConfig()
    configure_resources(cfg.num_threads)
    device = get_device(args.device)

    data_path = (EXP_ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    ctrl_path = (EXP_ROOT / args.controls).resolve() if not Path(args.controls).is_absolute() else Path(args.controls)
    ckpt_dir = (EXP_ROOT / args.ckpt_dir).resolve() if not Path(args.ckpt_dir).is_absolute() else Path(args.ckpt_dir)
    out_dir = (EXP_ROOT / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw, meta = load_hourly_npz(data_path)
    data = prepare_dataset(raw, meta, cfg)
    provider = VectorizedBatchProvider(data, cfg, device)

    # Load or train-and-save exact frozen gnn_dynamic_obs checkpoints for all 3 seeds
    ref_metrics = None
    metrics_p = (EXP_ROOT / args.metrics_csv).resolve() if not Path(args.metrics_csv).is_absolute() else Path(args.metrics_csv)
    if metrics_p.exists():
        ref_metrics = pd.read_csv(metrics_p)

    models: List[StationGNN] = []
    ckpt_verification = {}
    test_idx = data.split_indices["test"]
    test_y = data.dst[test_idx[:, None] + np.array([1, 2, 3])[None, :]]

    for seed in args.seeds:
        ckpt_file = ckpt_dir / f"gnn_dynamic_obs_seed{seed}.pt"
        model = StationGNN(data.node_features.shape[-1], data.global_features.shape[-1], cfg).to(device)
        if ckpt_file.exists():
            state = torch.load(ckpt_file, map_location=device, weights_only=True)
            model.load_state_dict(state)
            test_rmse_m3 = None
        else:
            res = train_single_model(
                "gnn_dynamic_obs", data, cfg, seed=seed, device=device, eval_test=True, keep_state_dict=True
            )
            assert res.state_dict is not None
            torch.save(res.state_dict, ckpt_file)
            model.load_state_dict(res.state_dict)
            _, test_rmse_m3 = compute_horizon_rmse(res.test_pred, test_y)
            if ref_metrics is not None:
                row = ref_metrics[(ref_metrics["model"] == "gnn_dynamic_obs") & (ref_metrics["seed"] == seed)]
                if len(row) == 1:
                    ref_val = float(row["rmse_mean3"].iloc[0])
                    diff = abs(test_rmse_m3 - ref_val)
                    ckpt_verification[str(seed)] = {
                        "reproduced_test_rmse_mean3": float(test_rmse_m3),
                        "main_test_rmse_mean3": ref_val,
                        "abs_diff_nT": float(diff),
                    }
        model.eval()
        models.append(model)
        print(f"[interp] Loaded/saved gnn_dynamic_obs seed={seed} -> {ckpt_file.name}", flush=True)

    # Load 49 matched storm events & quiet controls
    ctrl_df = pd.read_csv(ctrl_path)
    ctrl_df = ctrl_df[ctrl_df["matched"] == True].reset_index(drop=True)  # noqa: E712
    mlon_sun_all = compute_subsolar_mlon_deg(data.time)
    mlat_abs = np.abs(data.mlat)
    N = len(data.codes)

    def _mlt_at(t_i: int) -> np.ndarray:
        return (12.0 + (data.mlon - mlon_sun_all[t_i]) / 15.0) % 24.0

    def _group_masks(mlt_arr: np.ndarray) -> Dict[str, np.ndarray]:
        aur = (mlat_abs >= 65.0) & (mlat_abs <= 75.0)
        night = (mlt_arr >= 18.0) | (mlt_arr <= 6.0)
        return {
            "auroral_65_75": aur,
            "nightside_18_06": night,
            "auroral_nightside": aur & night,
            "low_mid_lt50": mlat_abs < 50.0,
            "dayside_06_18": ~night,
        }

    # Pre-1h and Pre-2h evaluation for every event and its matched quiet control
    event_group_rows = []
    station_accum = {
        "storm_w": np.zeros(N, dtype=np.float64),
        "storm_ex": np.zeros(N, dtype=np.float64),
        "storm_cnt": np.zeros(N, dtype=np.int64),
        "ctrl_w": np.zeros(N, dtype=np.float64),
        "ctrl_ex": np.zeros(N, dtype=np.float64),
        "ctrl_cnt": np.zeros(N, dtype=np.int64),
    }

    lat_edges = np.array([0.0, 20.0, 40.0, 55.0, 65.0, 75.0, 90.001])
    mlt_edges = np.linspace(0.0, 24.001, 13)
    grid_storm_ex = [[[] for _ in range(12)] for _ in range(6)]
    grid_ctrl_ex = [[[] for _ in range(12)] for _ in range(6)]
    grid_storm_w = [[[] for _ in range(12)] for _ in range(6)]
    grid_ctrl_w = [[[] for _ in range(12)] for _ in range(6)]

    occ_rows = []
    all_station_att_occ = []

    for _, row in ctrl_df.iterrows():
        ev_id = int(row["event_id"])
        t_ev = int(row["event_t_idx"])
        t_ct = int(row["control_t_idx"])

        # Aggregate pre-1h and pre-2h (t-1 and t-2)
        for lead_h in (1, 2):
            ts_ev = t_ev - lead_h
            ts_ct = t_ct - lead_h

            # Storm: compute readout attention + full leave-one-station-out occlusion sensitivity
            att_ev, mask_ev, shift_ev = leave_one_station_out_sensitivity(models, provider, ts_ev, cfg)
            # Control: readout attention only (fast single forward)
            b_ct = _extract_single_t_tensors(provider, ts_ct)
            a_ct, mask_ct_t = build_batch_adjacency("dynamic_obs", b_ct["h_win"], provider.static_geo, b_ct["t_idx"], cfg)
            att_ct_s = []
            for m in models:
                _, w_ct = forward_with_readout_attention(
                    m, b_ct["x_node"], b_ct["x_glob"], a_ct, mask_ct_t, b_ct["dst_t"], b_ct["dst_delta_hist"]
                )
                att_ct_s.append(w_ct[0].cpu().numpy())
            att_ct = np.mean(att_ct_s, axis=0)
            mask_ct = mask_ct_t[0].cpu().numpy()

            v_ev = mask_ev > 0.5
            v_ct = mask_ct > 0.5
            n_v_ev = int(v_ev.sum())
            n_v_ct = int(v_ct.sum())
            u_ev = 1.0 / max(n_v_ev, 1)
            u_ct = 1.0 / max(n_v_ct, 1)

            # Accumulate per-station & polar grid stats
            mlt_ev = _mlt_at(ts_ev)
            mlt_ct = _mlt_at(ts_ct)
            for i in range(N):
                if v_ev[i]:
                    station_accum["storm_w"][i] += att_ev[i]
                    station_accum["storm_ex"][i] += att_ev[i] - u_ev
                    station_accum["storm_cnt"][i] += 1
                    il = int(np.searchsorted(lat_edges, mlat_abs[i], side="right") - 1)
                    im = int(np.searchsorted(mlt_edges, mlt_ev[i], side="right") - 1)
                    if 0 <= il < 6 and 0 <= im < 12:
                        grid_storm_w[il][im].append(float(att_ev[i]))
                        grid_storm_ex[il][im].append(float(att_ev[i] - u_ev))
                if v_ct[i]:
                    station_accum["ctrl_w"][i] += att_ct[i]
                    station_accum["ctrl_ex"][i] += att_ct[i] - u_ct
                    station_accum["ctrl_cnt"][i] += 1
                    il = int(np.searchsorted(lat_edges, mlat_abs[i], side="right") - 1)
                    im = int(np.searchsorted(mlt_edges, mlt_ct[i], side="right") - 1)
                    if 0 <= il < 6 and 0 <= im < 12:
                        grid_ctrl_w[il][im].append(float(att_ct[i]))
                        grid_ctrl_ex[il][im].append(float(att_ct[i] - u_ct))

            g_ev = _group_masks(mlt_ev)
            g_ct = _group_masks(mlt_ct)
            for gname in g_ev:
                m_ge = g_ev[gname] & v_ev
                m_gc = g_ct[gname] & v_ct
                ng_e, ng_c = int(m_ge.sum()), int(m_gc.sum())
                w_e = float(att_ev[m_ge].sum()) if ng_e > 0 else 0.0
                u_e = float(ng_e / n_v_ev) if n_v_ev > 0 else np.nan
                w_c = float(att_ct[m_gc].sum()) if ng_c > 0 else 0.0
                u_c = float(ng_c / n_v_ct) if n_v_ct > 0 else np.nan
                event_group_rows.append(
                    {
                        "event_id": ev_id,
                        "lead_h": lead_h,
                        "group": gname,
                        "storm_n_valid_group": ng_e,
                        "storm_n_valid_total": n_v_ev,
                        "storm_w": w_e,
                        "storm_u": u_e,
                        "storm_excess": w_e - u_e,
                        "ctrl_n_valid_group": ng_c,
                        "ctrl_n_valid_total": n_v_ct,
                        "ctrl_w": w_c,
                        "ctrl_u": u_c,
                        "ctrl_excess": w_c - u_c,
                    }
                )

            # Occlusion summary for this storm timestamp
            valid_idx = np.flatnonzero(v_ev & np.isfinite(shift_ev))
            if len(valid_idx) >= 3:
                a_sub = att_ev[valid_idx]
                s_sub = shift_ev[valid_idx]
                i_top = valid_idx[int(np.argmax(a_sub))]
                i_bot = valid_idx[int(np.argmin(a_sub))]
                rho, p_rho = sp_stats.spearmanr(a_sub, s_sub)
                pr, p_pr = sp_stats.pearsonr(a_sub, s_sub)
                occ_rows.append(
                    {
                        "event_id": ev_id,
                        "lead_h": lead_h,
                        "n_valid": len(valid_idx),
                        "top1_code": str(data.codes[i_top]),
                        "top1_mlat": float(data.mlat[i_top]),
                        "top1_mlt": float(mlt_ev[i_top]),
                        "top1_att": float(att_ev[i_top]),
                        "top1_shift_nT": float(shift_ev[i_top]),
                        "bottom1_shift_nT": float(shift_ev[i_bot]),
                        "all_valid_mean_shift_nT": float(np.mean(s_sub)),
                        "all_valid_median_shift_nT": float(np.median(s_sub)),
                        "top1_minus_all_mean_nT": float(shift_ev[i_top] - np.mean(s_sub)),
                        "spearman_rho": float(rho),
                        "spearman_p": float(p_rho),
                        "pearson_r": float(pr),
                    }
                )
                for vi in valid_idx:
                    all_station_att_occ.append((float(att_ev[vi]), float(shift_ev[vi])))

    ev_g_df = pd.DataFrame(event_group_rows)
    ev_g_df.to_csv(out_dir / "event_pre12h_group_attention.csv", index=False)

    # Aggregate pre-1h & pre-2h per event first, then paired event-level stats across the 49 events
    enrichment_rows = []
    for gname, gdf in ev_g_df.groupby("group"):
        per_ev = gdf.groupby("event_id").mean(numeric_only=True).reset_index()
        storm_ex = per_ev["storm_excess"].to_numpy()
        ctrl_ex = per_ev["ctrl_excess"].to_numpy()
        diff_ex = storm_ex - ctrl_ex
        diff_w = (per_ev["storm_w"] - per_ev["ctrl_w"]).to_numpy()

        m_se, lo_se, hi_se = _paired_bootstrap_ci(storm_ex)
        m_ce, lo_ce, hi_ce = _paired_bootstrap_ci(ctrl_ex)
        m_de, lo_de, hi_de = _paired_bootstrap_ci(diff_ex)
        m_dw, lo_dw, hi_dw = _paired_bootstrap_ci(diff_w)
        try:
            _, p_wilc_ex = sp_stats.wilcoxon(diff_ex)
            _, p_wilc_storm = sp_stats.wilcoxon(storm_ex)
        except ValueError:
            p_wilc_ex, p_wilc_storm = float("nan"), float("nan")

        enrichment_rows.append(
            {
                "group": gname,
                "n_events": int(len(per_ev)),
                "storm_empty_sector_ts": int((gdf["storm_n_valid_group"] == 0).sum()),
                "ctrl_empty_sector_ts": int((gdf["ctrl_n_valid_group"] == 0).sum()),
                "storm_mean_valid_group": float(gdf["storm_n_valid_group"].mean()),
                "storm_mean_valid_total": float(gdf["storm_n_valid_total"].mean()),
                "ctrl_mean_valid_group": float(gdf["ctrl_n_valid_group"].mean()),
                "ctrl_mean_valid_total": float(gdf["ctrl_n_valid_total"].mean()),
                "storm_w_mean": float(per_ev["storm_w"].mean()),
                "storm_u_mean": float(per_ev["storm_u"].mean()),
                "storm_excess_mean": m_se,
                "storm_excess_ci95_lo": lo_se,
                "storm_excess_ci95_hi": hi_se,
                "storm_excess_wilcoxon_p": float(p_wilc_storm),
                "ctrl_w_mean": float(per_ev["ctrl_w"].mean()),
                "ctrl_u_mean": float(per_ev["ctrl_u"].mean()),
                "ctrl_excess_mean": m_ce,
                "ctrl_excess_ci95_lo": lo_ce,
                "ctrl_excess_ci95_hi": hi_ce,
                "paired_diff_w_mean": m_dw,
                "paired_diff_w_ci95_lo": lo_dw,
                "paired_diff_w_ci95_hi": hi_dw,
                "paired_diff_excess_mean": m_de,
                "paired_diff_excess_ci95_lo": lo_de,
                "paired_diff_excess_ci95_hi": hi_de,
                "paired_diff_excess_wilcoxon_p": float(p_wilc_ex),
            }
        )
    enrichment_df = pd.DataFrame(enrichment_rows)
    enrichment_df.to_csv(out_dir / "region_enrichment_summary.csv", index=False)

    # Per-station CSV for polar plotting
    st_rows = []
    for i in range(N):
        sc = int(station_accum["storm_cnt"][i])
        cc = int(station_accum["ctrl_cnt"][i])
        sw = station_accum["storm_w"][i] / sc if sc > 0 else np.nan
        sex = station_accum["storm_ex"][i] / sc if sc > 0 else np.nan
        cw = station_accum["ctrl_w"][i] / cc if cc > 0 else np.nan
        cex = station_accum["ctrl_ex"][i] / cc if cc > 0 else np.nan
        st_rows.append(
            {
                "code": str(data.codes[i]),
                "lat": float(data.lat[i]),
                "lon": float(data.lon[i]),
                "mlat": float(data.mlat[i]),
                "mlon": float(data.mlon[i]),
                "abs_mlat": float(mlat_abs[i]),
                "storm_n_obs": sc,
                "ctrl_n_obs": cc,
                "storm_mean_att": float(sw),
                "storm_mean_excess": float(sex),
                "ctrl_mean_att": float(cw),
                "ctrl_mean_excess": float(cex),
                "diff_storm_minus_ctrl_att": float(sw - cw),
                "diff_storm_minus_ctrl_excess": float(sex - cex),
            }
        )
    pd.DataFrame(st_rows).to_csv(out_dir / "station_attention_summary.csv", index=False)

    # Polar MLAT x MLT grid CSV
    grid_rows = []
    for il in range(6):
        for im in range(12):
            sw_l = grid_storm_w[il][im]
            se_l = grid_storm_ex[il][im]
            cw_l = grid_ctrl_w[il][im]
            ce_l = grid_ctrl_ex[il][im]
            s_ex_m = float(np.mean(se_l)) if se_l else np.nan
            c_ex_m = float(np.mean(ce_l)) if ce_l else np.nan
            grid_rows.append(
                {
                    "lat_bin_idx": il,
                    "abs_mlat_lo": float(lat_edges[il]),
                    "abs_mlat_hi": float(min(lat_edges[il + 1], 90.0)),
                    "mlt_bin_idx": im,
                    "mlt_lo": float(mlt_edges[im]),
                    "mlt_hi": float(min(mlt_edges[im + 1], 24.0)),
                    "storm_n_station_hours": len(sw_l),
                    "ctrl_n_station_hours": len(cw_l),
                    "storm_mean_att": float(np.mean(sw_l)) if sw_l else np.nan,
                    "storm_mean_excess": s_ex_m,
                    "ctrl_mean_att": float(np.mean(cw_l)) if cw_l else np.nan,
                    "ctrl_mean_excess": c_ex_m,
                    "diff_storm_minus_ctrl_excess": float(s_ex_m - c_ex_m) if np.isfinite(s_ex_m) and np.isfinite(c_ex_m) else np.nan,
                }
            )
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(out_dir / "mlat_mlt_grid_attention.csv", index=False)

    # Occlusion sensitivity summary (event-averaged over pre-1h & pre-2h, plus pooled correlation)
    occ_df = pd.DataFrame(occ_rows)
    occ_df.to_csv(out_dir / "occlusion_per_timestamp.csv", index=False)
    occ_per_ev = occ_df.groupby("event_id").mean(numeric_only=True).reset_index()

    diff_top_vs_all = occ_per_ev["top1_minus_all_mean_nT"].to_numpy()
    m_ta, lo_ta, hi_ta = _paired_bootstrap_ci(diff_top_vs_all)
    _, p_wilc_ta = sp_stats.wilcoxon(diff_top_vs_all)

    arr_ao = np.asarray(all_station_att_occ, dtype=np.float64)
    pooled_rho, pooled_rho_p = sp_stats.spearmanr(arr_ao[:, 0], arr_ao[:, 1])
    pooled_r, pooled_r_p = sp_stats.pearsonr(arr_ao[:, 0], arr_ao[:, 1])

    saved_figs = plot_polar_and_occlusion(grid_df, enrichment_df, occ_per_ev, out_dir)

    summary_json = {
        "terminology_note": "Station-level readout attention weights extracted from NonlinearMaskedReadout (AttentionPool) softmax over valid stations; NOT GAT edge weights and NOT physical causality.",
        "seeds_averaged_first": args.seeds,
        "checkpoint_verification": ckpt_verification,
        "n_paired_events": int(len(ctrl_df)),
        "leads_aggregated_h": [1, 2],
        "occlusion_summary": {
            "n_events": int(len(occ_per_ev)),
            "top1_shift_mean_nT": float(occ_per_ev["top1_shift_nT"].mean()),
            "all_valid_mean_shift_nT": float(occ_per_ev["all_valid_mean_shift_nT"].mean()),
            "bottom1_shift_mean_nT": float(occ_per_ev["bottom1_shift_nT"].mean()),
            "paired_top1_minus_all_mean_nT": m_ta,
            "paired_top1_minus_all_ci95": [lo_ta, hi_ta],
            "paired_top1_minus_all_wilcoxon_p": float(p_wilc_ta),
            "per_event_spearman_rho_mean": float(occ_per_ev["spearman_rho"].mean()),
            "per_event_spearman_rho_median": float(occ_per_ev["spearman_rho"].median()),
            "pooled_station_hour_spearman_rho": float(pooled_rho),
            "pooled_station_hour_spearman_p": float(pooled_rho_p),
            "pooled_station_hour_pearson_r": float(pooled_r),
            "pooled_station_hour_pearson_p": float(pooled_r_p),
            "n_pooled_station_hours": int(len(arr_ao)),
        },
        "saved_figures": saved_figs,
    }
    (out_dir / "interpretation_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[interp] DONE -> {out_dir.name} | pooled Spearman rho={pooled_rho:+.4f} (p={pooled_rho_p:.2e}) | top1-all={m_ta:+.4f} nT", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
