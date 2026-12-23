"""Publication-grade figure generation (PDF + PNG) for Dst GNN ablation & storm case studies."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Clean publication typography (avoid missing-glyph warnings across macOS/Linux)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial Unicode MS", "PingFang SC", "Heiti SC", "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

MODEL_DISPLAY = {
    "persistence": "Persistence",
    "obrien_mcpherron_2000": "O'Brien-McPherron (2000)",
    "ridge_dst_sw": "Ridge (Dst+SW)",
    "mlp_dst_sw": "MLP (Dst+SW)",
    "nograph_station_gru": "No-Graph Station GRU",
    "gnn_identity": "GNN (Identity A=I)",
    "gnn_static_geo": "GNN (Static Geo)",
    "gnn_dynamic_perm": "GNN (Permuted PAP^T)",
    "gnn_dynamic_obs": "GNN (Dynamic Obs)",
}

MODEL_COLORS = {
    "persistence": "#7f7f7f",
    "obrien_mcpherron_2000": "#17becf",
    "ridge_dst_sw": "#8c564b",
    "mlp_dst_sw": "#e377c2",
    "nograph_station_gru": "#ff7f0e",
    "gnn_identity": "#9467bd",
    "gnn_static_geo": "#2ca02c",
    "gnn_dynamic_perm": "#d62728",
    "gnn_dynamic_obs": "#1f77b4",
}


def _save_fig(fig: plt.Figure, out_stem: Path) -> List[str]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in (".pdf", ".png"):
        p = out_stem.with_suffix(ext)
        fig.savefig(p)
        paths.append(str(p))
    plt.close(fig)
    return paths


def plot_model_comparison(
    summary_df: pd.DataFrame,
    bootstrap_pairs: Dict[str, Dict[str, Dict[str, float]]],
    out_dir: Path,
) -> List[str]:
    """Fig 1: Multi-horizon RMSE comparison + Paired block-bootstrap ΔRMSE 95% CI."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Grouped bar chart of RMSE (h=1, h=2, h=3, mean3)
    ax = axes[0]
    models = [m for m in MODEL_DISPLAY if m in set(summary_df["model"])]
    x = np.arange(len(models))
    width = 0.20
    cols = [("rmse_h1_mean", "rmse_h1_std", "t+1h", "#4e79a7"),
            ("rmse_h2_mean", "rmse_h2_std", "t+2h", "#f28e2b"),
            ("rmse_h3_mean", "rmse_h3_std", "t+3h", "#e15759"),
            ("rmse_mean3_mean", "rmse_mean3_std", "3h Mean", "#2b2d42")]

    sub = summary_df.set_index("model")
    for k, (mc, sc, lbl, col) in enumerate(cols):
        vals = [sub.loc[m, mc] for m in models]
        errs = [sub.loc[m, sc] for m in models]
        ax.bar(x + (k - 1.5) * width, vals, width, yerr=errs, capsize=2, label=lbl, color=col, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_DISPLAY[m] for m in models], rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Test RMSE (nT)")
    ax.set_title("(a) Test Set RMSE Across Horizons (Mean ± Seed SD)")
    ax.legend(frameon=False, ncol=2, fontsize=8.5)

    # Panel B: Paired contiguous-block bootstrap ΔRMSE (GNN Dynamic Obs minus baseline) on 3-horizon mean
    ax2 = axes[1]
    pair_keys = [k for k in bootstrap_pairs.keys()]
    y_pos = np.arange(len(pair_keys))
    deltas = []
    lo_errs = []
    hi_errs = []
    labels = []
    colors = []
    for k in pair_keys:
        entry = bootstrap_pairs[k]["mean3"]
        d = entry["delta_rmse"]
        lo = entry["delta_ci95_lo"]
        hi = entry["delta_ci95_hi"]
        deltas.append(d)
        lo_errs.append(max(0.0, d - lo))
        hi_errs.append(max(0.0, hi - d))
        other = k.replace("gnn_dynamic_obs_vs_", "")
        labels.append(f"vs {MODEL_DISPLAY.get(other, other)}")
        colors.append("#1f77b4" if hi < 0 else ("#d62728" if lo > 0 else "#666666"))

    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    for i in range(len(pair_keys)):
        ax2.errorbar(
            deltas[i],
            y_pos[i],
            xerr=[[lo_errs[i]], [hi_errs[i]]],
            fmt="o",
            color=colors[i],
            capsize=4,
            linewidth=1.8,
            markersize=6,
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired ΔRMSE (nT) [GNN Dynamic Obs − Baseline]\n(< 0 favors Dynamic Obs GNN)")
    ax2.set_title("(b) 3h-Mean RMSE Paired Block-Bootstrap 95% CI")

    fig.tight_layout()
    return _save_fig(fig, out_dir / "fig1_model_comparison")


def plot_may2024_storm(
    times_issue: np.ndarray,
    obs_h1: np.ndarray,
    obs_h3: np.ndarray,
    preds_by_model: Dict[str, np.ndarray],
    bz_full: np.ndarray,
    speed_full: np.ndarray,
    full_time: np.ndarray,
    graph_density_series: Optional[np.ndarray],
    out_dir: Path,
    start_str: str = "2024-05-09T00",
    end_str: str = "2024-05-15T00",
) -> List[str]:
    """Fig 2: May 2024 Gannon Superstorm multi-panel case study (h=1, h=3, solar wind & graph density)."""
    t0 = np.datetime64(start_str, "h")
    t1 = np.datetime64(end_str, "h")

    t_h1 = times_issue + np.timedelta64(1, "h")
    t_h3 = times_issue + np.timedelta64(3, "h")
    m1 = (t_h1 >= t0) & (t_h1 <= t1)
    m3 = (t_h3 >= t0) & (t_h3 <= t1)
    m_sw = (full_time >= t0) & (full_time <= t1)

    if not np.any(m1) or not np.any(m3):
        return []

    n_panels = 3 if graph_density_series is not None else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(11.5, 3.2 * n_panels), sharex=True)
    if n_panels == 2:
        ax1, ax2 = axes
        ax3 = None
    else:
        ax1, ax2, ax3 = axes

    show_models = [
        m for m in ("persistence", "obrien_mcpherron_2000", "mlp_dst_sw", "nograph_station_gru", "gnn_dynamic_perm", "gnn_dynamic_obs")
        if m in preds_by_model
    ]

    # Panel A: t+3h Forecast during May 2024 Gannon Superstorm
    dt3 = pd.to_datetime(t_h3[m3])
    ax1.plot(dt3, obs_h3[m3], color="black", linewidth=2.2, label="Observed Dst", zorder=10)
    for m in show_models:
        lw = 2.0 if m == "gnn_dynamic_obs" else 1.25
        ls = "--" if m in ("persistence", "gnn_dynamic_perm") else "-"
        ax1.plot(dt3, preds_by_model[m][m3, 2], color=MODEL_COLORS[m], linewidth=lw, linestyle=ls, label=MODEL_DISPLAY[m])

    ax1.axhline(-50, color="#ff9800", linestyle=":", linewidth=1.1, label="-50 nT / -100 nT thresholds")
    ax1.axhline(-100, color="#d62728", linestyle=":", linewidth=1.1)
    i_min = int(np.nanargmin(obs_h3[m3]))
    ax1.scatter([dt3[i_min]], [obs_h3[m3][i_min]], color="black", s=45, zorder=12)
    ax1.annotate(
        f"Obs min: {obs_h3[m3][i_min]:.0f} nT",
        xy=(dt3[i_min], obs_h3[m3][i_min]),
        xytext=(12, 10),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
    )
    ax1.set_ylabel("Dst (nT)")
    ax1.set_title("May 2024 Gannon Superstorm: 3-Hour-Ahead Dst Forecasts (Test Set)")
    ax1.legend(loc="lower left", ncol=3, fontsize=8.0, frameon=True, framealpha=0.85)

    # Panel B: t+1h Forecast vs Observed
    dt1 = pd.to_datetime(t_h1[m1])
    ax2.plot(dt1, obs_h1[m1], color="black", linewidth=2.2, label="Observed Dst", zorder=10)
    for m in show_models:
        lw = 2.0 if m == "gnn_dynamic_obs" else 1.25
        ls = "--" if m in ("persistence", "gnn_dynamic_perm") else "-"
        ax2.plot(dt1, preds_by_model[m][m1, 0], color=MODEL_COLORS[m], linewidth=lw, linestyle=ls, label=MODEL_DISPLAY[m])
    ax2.axhline(-50, color="#ff9800", linestyle=":", linewidth=1.0)
    ax2.axhline(-100, color="#d62728", linestyle=":", linewidth=1.0)
    ax2.set_ylabel("Dst (nT)")
    ax2.set_title("1-Hour-Ahead Dst Forecasts")

    # Panel C: Solar wind IMF Bz & dynamic graph edge density
    if ax3 is not None:
        dt_sw = pd.to_datetime(full_time[m_sw])
        ax3.plot(dt_sw, bz_full[m_sw], color="#1f77b4", linewidth=1.3, label="IMF Bz (GSM, nT)")
        ax3.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax3.set_ylabel("IMF Bz (nT)", color="#1f77b4")
        ax3.tick_params(axis="y", labelcolor="#1f77b4")

        ax3_r = ax3.twinx()
        ax3_r.spines["top"].set_visible(False)
        ax3_r.plot(dt1, graph_density_series[m1], color="#d62728", linewidth=1.5, alpha=0.9, label="Active Graph Edge Density (r ≥ 0.7)")
        ax3_r.set_ylabel("Dynamic Graph Edge Density", color="#d62728")
        ax3_r.tick_params(axis="y", labelcolor="#d62728")
        ax3.set_title("Solar Wind IMF Bz and Observed 12h ΔH Station Graph Synchronization")

        h_l, l_l = ax3.get_legend_handles_labels()
        h_r, l_r = ax3_r.get_legend_handles_labels()
        ax3.legend(h_l + h_r, l_l + l_r, loc="upper right", fontsize=8.5, frameon=True, framealpha=0.85)
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))
    else:
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))

    fig.tight_layout()
    return _save_fig(fig, out_dir / "fig2_may2024_storm")


def plot_event_warnings(warning_df: pd.DataFrame, out_dir: Path) -> List[str]:
    """Fig 3: Event-level first-crossing warning POD, FAR, CSI for -50 nT and -100 nT (pre-1h & pre-up-to-3h)."""
    sub = warning_df[warning_df["mode"].isin(["pre_1h", "pre_upto_3h"])].copy()
    if sub.empty:
        return []

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.0), sharey=True)
    panels = [
        (-50.0, "pre_1h", "(a) -50 nT First-Crossing (Pre-1h Warning)"),
        (-50.0, "pre_upto_3h", "(b) -50 nT First-Crossing (Pre-1..3h Warning)"),
        (-100.0, "pre_1h", "(c) -100 nT First-Crossing (Pre-1h Warning)"),
        (-100.0, "pre_upto_3h", "(d) -100 nT First-Crossing (Pre-1..3h Warning)"),
    ]

    for ax, (thr, mode, title) in zip(axes.flat, panels):
        dfp = sub[(sub["threshold_nT"] == thr) & (sub["mode"] == mode)]
        models = [m for m in MODEL_DISPLAY if m in set(dfp["model"])]
        dfp = dfp.set_index("model").loc[models]
        x = np.arange(len(models))
        w = 0.25
        ax.bar(x - w, dfp["pod"].fillna(0), w, label="POD (Hit Rate)", color="#1f77b4")
        ax.bar(x, dfp["far"].fillna(0), w, label="FAR (False Alarm Ratio)", color="#d62728")
        ax.bar(x + w, dfp["csi"].fillna(0), w, label="CSI", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_DISPLAY[m] for m in models], rotation=28, ha="right", fontsize=8.0)
        ax.set_ylim(0.0, 1.08)
        ax.set_title(title, fontsize=10.0)
        ax.set_ylabel("Score")
        if thr == -50.0 and mode == "pre_1h":
            ax.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    return _save_fig(fig, out_dir / "fig3_event_warnings")


def plot_autoresearch_trajectory(tsv_path: Path, out_dir: Path) -> List[str]:
    """Fig 4: AutoResearch classic --no-fork validation 3-horizon mean RMSE trajectory."""
    if not tsv_path.exists():
        return []
    df = pd.read_csv(tsv_path, sep="\t", comment="#")
    if df.empty:
        return []

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    iters = df["iteration"].to_numpy()
    metrics = df["metric"].astype(float).to_numpy()
    statuses = df["status"].astype(str).tolist()

    # Best-so-far incumbent envelope
    best_line = []
    cur_best = float("inf")
    for m, s in zip(metrics, statuses):
        if s in ("baseline", "keep") and m < cur_best:
            cur_best = m
        best_line.append(cur_best)

    ax.plot(iters, best_line, color="#1f77b4", linewidth=2.0, linestyle="-", label="Incumbent Val 3h-Mean RMSE")
    for it, val, st, desc in zip(iters, metrics, statuses, df["description"].astype(str)):
        if st == "baseline":
            ax.scatter([it], [val], color="#2b2d42", s=70, zorder=5, label="Baseline")
        elif st == "keep":
            ax.scatter([it], [val], color="#2ca02c", s=70, zorder=5, label="Keep")
        else:
            ax.scatter([it], [val], color="#d62728", marker="x", s=75, linewidths=2.0, zorder=5, label="Discard / Revert")
        short_desc = (desc[:28] + "...") if len(desc) > 31 else desc
        ax.annotate(short_desc, (it, val), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5)

    # Deduplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), frameon=False, fontsize=8.5, loc="upper right")
    ax.set_xlabel("AutoResearch Iteration")
    ax.set_ylabel("Validation 3-Horizon Mean RMSE (nT)")
    ax.set_title("AutoResearch Classic (--no-fork) Validation Trajectory (Lower is Better)")
    ax.set_xticks(iters)
    fig.tight_layout()
    return _save_fig(fig, out_dir / "fig4_autoresearch_trajectory")
