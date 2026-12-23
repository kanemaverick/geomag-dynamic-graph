"""Publication-grade scientific figures (vector PDF + 300 DPI PNG) for geomagnetic network physics."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .network import HIGH_MLAT_MIN, LOW_MLAT_MAX, WindowCorrelationResult

# Colorblind-safe Okabe-Ito inspired scientific palette
PALETTE = {
    "storm": "#C0392B",      # vermilion / deep red
    "control": "#2E86AB",    # steel blue
    "cmr": "#1B9E77",        # teal green
    "cmr_cos": "#7570B3",    # muted purple
    "t60": "#E69F00",        # amber
    "t70": "#C0392B",        # red
    "t80": "#5D3A9B",        # indigo
    "dst100": "#7F1D1D",     # dark crimson
    "high": "#D55E00",       # high-lat orange-red
    "mid": "#7F8C8D",        # mid-lat slate gray
    "low": "#0072B2",        # low-lat blue
    "edge_hl": "#C0392B",    # cross-lat edge
    "edge_other": "#95A5A6", # within-band edge
    "shade_pre": "#FDEBD0",
    "shade_far": "#EBF5FB",
}


def apply_pub_style() -> None:
    """Apply clean JGR/Nature-grade matplotlib rcParams."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.fontsize": 7.5,
            "legend.frameon": True,
            "legend.framealpha": 0.88,
            "legend.edgecolor": "#CCCCCC",
            "grid.alpha": 0.28,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,  # TrueType fonts in vector PDF
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=dpi)
    plt.close(fig)
    return {"pdf": str(pdf_path), "png": str(png_path)}


def plot_network_snapshots(
    snapshots: Sequence[dict[str, object]],
    lon: np.ndarray,
    lat: np.ndarray,
    mlat: np.ndarray,
    out_dir: Path,
    threshold: float = 0.7,
    stem: str = "fig1_network_snapshots",
) -> dict[str, str]:
    """Fig 1: Multi-panel geomagnetic observatory correlation network snapshots.

    Each item in `snapshots` is a dict containing:
      - label: panel title (e.g., '(a) Quiet Baseline')
      - time_label: UTC timestamp string
      - dst: float Dst (nT)
      - wres: WindowCorrelationResult
      - topo: dict from compute_topology_from_corr
    """
    apply_pub_style()
    n_panels = len(snapshots)
    ncols = 2
    nrows = max(1, (n_panels + 1) // 2)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(11.2, 4.3 * nrows), sharex=True, sharey=True
    )
    axes_flat = np.atleast_1d(axes).ravel()

    abs_mlat_all = np.abs(mlat)
    is_high_all = np.isfinite(abs_mlat_all) & (abs_mlat_all >= HIGH_MLAT_MIN)
    is_low_all = np.isfinite(abs_mlat_all) & (abs_mlat_all < LOW_MLAT_MAX)

    for idx, snap in enumerate(snapshots):
        ax = axes_flat[idx]
        wres: WindowCorrelationResult = snap["wres"]  # type: ignore[assignment]
        topo: dict[str, float] = snap["topo"]  # type: ignore[assignment]

        # Plot inactive stations faintly
        ax.scatter(
            lon,
            lat,
            s=10,
            c="#E0E0E0",
            marker="o",
            linewidths=0.3,
            edgecolors="#BDBDBD",
            zorder=1,
            label="Inactive station" if idx == 0 else None,
        )

        # Reference latitude lines (approximate geomagnetic guides)
        for glat in (-60, -40, 0, 40, 60):
            ax.axhline(
                glat,
                color="#B0BEC5",
                lw=0.45,
                ls="--" if glat != 0 else ":",
                alpha=0.55,
                zorder=0,
            )

        act = wres.active_idx
        if act.size > 0:
            adj = wres.valid_pair & (wres.corr >= threshold)
            deg = adj.sum(axis=1)
            lon_a = lon[act]
            lat_a = lat[act]
            high_a = is_high_all[act]
            low_a = is_low_all[act]
            mid_a = ~(high_a | low_a)

            # Draw edges (within-band first, then cross-latitude HL on top)
            iu, ju = np.where(np.triu(adj, k=1))
            other_segments = []
            hl_segments = []
            for a_i, b_i in zip(iu, ju):
                # Avoid ugly horizontal wrap lines across antimeridian (>180 deg)
                if abs(lon_a[a_i] - lon_a[b_i]) > 180.0:
                    continue
                is_hl = (high_a[a_i] and low_a[b_i]) or (low_a[a_i] and high_a[b_i])
                seg = ((lon_a[a_i], lon_a[b_i]), (lat_a[a_i], lat_a[b_i]))
                if is_hl:
                    hl_segments.append(seg)
                else:
                    other_segments.append(seg)

            # Cap drawn background edges if extremely dense to keep PDF crisp & lightweight
            if len(other_segments) > 1200:
                step = max(1, len(other_segments) // 1200)
                other_segments = other_segments[::step]
            for xs, ys in other_segments:
                ax.plot(xs, ys, color=PALETTE["edge_other"], lw=0.45, alpha=0.28, zorder=2)

            if len(hl_segments) > 800:
                step = max(1, len(hl_segments) // 800)
                hl_segments = hl_segments[::step]
            for xs, ys in hl_segments:
                ax.plot(xs, ys, color=PALETTE["edge_hl"], lw=0.75, alpha=0.55, zorder=3)

            # Node sizes scaled by degree
            sizes = 18.0 + 3.2 * np.minimum(deg, 30)
            for mask, color, lbl in (
                (high_a, PALETTE["high"], r"High $|\mathrm{MLAT}|\geq 60^\circ$"),
                (mid_a, PALETTE["mid"], r"Mid $40^\circ\leq|\mathrm{MLAT}|<60^\circ$"),
                (low_a, PALETTE["low"], r"Low $|\mathrm{MLAT}|<40^\circ$"),
            ):
                if np.any(mask):
                    ax.scatter(
                        lon_a[mask],
                        lat_a[mask],
                        s=sizes[mask],
                        c=color,
                        edgecolors="white",
                        linewidths=0.45,
                        zorder=4,
                        label=lbl if idx == 0 else None,
                    )

        dst_val = snap.get("dst", np.nan)
        title_str = f"{snap['label']}  ({snap['time_label']})"
        ax.set_title(title_str, loc="left", pad=6)

        rho = topo.get("edge_density", np.nan)
        rho_hl = topo.get("cross_lat_norm_density", np.nan)
        lcc = topo.get("lcc_fraction", np.nan)
        n_act = int(topo.get("n_active", 0))
        info = (
            f"Dst = {dst_val:.0f} nT | $N_{{act}}$ = {n_act}\n"
            f"$\\rho$ = {rho:.3f} | $\\rho_{{HL}}$ = {rho_hl:.3f} | LCC = {lcc:.2f}"
        )
        ax.text(
            0.02,
            0.04,
            info,
            transform=ax.transAxes,
            fontsize=7.4,
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BDBDBD", alpha=0.90),
            zorder=6,
        )
        ax.set_xlim(-185, 185)
        ax.set_ylim(-85, 88)
        ax.grid(True, linestyle=":", alpha=0.25)

    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    for i in range(nrows):
        axes_flat[i * ncols].set_ylabel("Geographic Latitude (°)")
    for j in range(ncols):
        axes_flat[(nrows - 1) * ncols + j].set_xlabel("Geographic Longitude (°)")

    # Legend on first panel + dummy handles for edges
    handles, labels = axes_flat[0].get_legend_handles_labels()
    handles.extend(
        [
            plt.Line2D([0], [0], color=PALETTE["edge_hl"], lw=1.2, label="Cross-lat edge (High–Low)"),
            plt.Line2D([0], [0], color=PALETTE["edge_other"], lw=0.9, alpha=0.6, label="Other edge ($r \\geq %.1f$)" % threshold),
        ]
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
    )
    fig.text(
        0.5,
        0.005,
        "Timestamps mark UTC interval end (causal publication time = interval start + 1 h; 12-h rolling ΔH window). Node marker size scales with station degree k.",
        ha="center",
        fontsize=7.6,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.93))
    return _save_fig(fig, out_dir, stem)


def plot_superposed_epoch(
    sea_dst50: pd.DataFrame,
    sea_dst100: pd.DataFrame | None,
    n_events_50: int,
    n_events_100: int,
    out_dir: Path,
    stem: str = "fig2_superposed_epoch",
) -> dict[str, str]:
    """Fig 2: Superposed epoch analysis (-24..+24 h) of storm events vs matched quiet controls."""
    apply_pub_style()
    fig, axes = plt.subplots(3, 2, figsize=(11.4, 9.6), sharex=True)

    def _sub(df: pd.DataFrame, metric: str) -> pd.DataFrame:
        return df[df["metric"] == metric].sort_values("lag_h")

    def _decorate(ax: plt.Axes, title: str, ylabel: str) -> None:
        ax.axvspan(-24, -15, color=PALETTE["shade_far"], alpha=0.55, zorder=0, label=None)
        ax.axvspan(-3, -1, color=PALETTE["shade_pre"], alpha=0.80, zorder=0, label=None)
        ax.axvline(0, color="#222222", lw=1.0, ls="--", zorder=2)
        ax.set_title(title, loc="left", pad=5)
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.set_xlim(-24, 24)
        ax.set_xticks(range(-24, 25, 6))

    # Panel (a): Dst & Southward IMF Bz / Ey
    ax = axes[0, 0]
    _decorate(ax, f"(a) Dst & Solar Wind Driver (Dst ≤ −50 nT, N = {n_events_50})", "Dst (nT)")
    d_dst = _sub(sea_dst50, "dst")
    if not d_dst.empty:
        ax.plot(d_dst["lag_h"], d_dst["storm_mean"], color=PALETTE["storm"], lw=1.8, label="Storm Dst")
        ax.fill_between(
            d_dst["lag_h"], d_dst["storm_ci95_lo"], d_dst["storm_ci95_hi"], color=PALETTE["storm"], alpha=0.18
        )
        ax.plot(d_dst["lag_h"], d_dst["ctrl_mean"], color=PALETTE["control"], lw=1.4, ls="--", label="Matched control Dst")
        ax.fill_between(
            d_dst["lag_h"], d_dst["ctrl_ci95_lo"], d_dst["ctrl_ci95_hi"], color=PALETTE["control"], alpha=0.14
        )
    ax.axhline(-50, color="#888888", lw=0.7, ls=":")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    d_bz = _sub(sea_dst50, "bz")
    if not d_bz.empty:
        ax2.plot(d_bz["lag_h"], d_bz["storm_mean"], color="#1B9E77", lw=1.2, ls="-.", label="Storm IMF $B_z$")
        ax2.set_ylabel("IMF $B_z$ GSM (nT)", color="#1B9E77")
        ax2.tick_params(axis="y", colors="#1B9E77")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left")

    # Panel (b): Edge Density (r>=0.7) Raw vs Control vs CMR
    ax = axes[0, 1]
    _decorate(ax, "(b) Network Edge Density ($r \\geq 0.7$, Raw vs CMR)", "Edge Density $\\rho$")
    for metric, col, ls, lbl in (
        ("raw_t70_edge_density", PALETTE["storm"], "-", "Storm (Raw)"),
        ("cmr_t70_edge_density", PALETTE["cmr"], "-", "Storm (CMR-mean)"),
    ):
        d = _sub(sea_dst50, metric)
        if not d.empty:
            ax.plot(d["lag_h"], d["storm_mean"], color=col, lw=1.7, ls=ls, label=lbl)
            ax.fill_between(d["lag_h"], d["storm_ci95_lo"], d["storm_ci95_hi"], color=col, alpha=0.16)
    d_raw = _sub(sea_dst50, "raw_t70_edge_density")
    if not d_raw.empty:
        ax.plot(d_raw["lag_h"], d_raw["ctrl_mean"], color=PALETTE["control"], lw=1.4, ls="--", label="Control (Raw)")
        ax.fill_between(
            d_raw["lag_h"], d_raw["ctrl_ci95_lo"], d_raw["ctrl_ci95_hi"], color=PALETTE["control"], alpha=0.14
        )
    d_cmr = _sub(sea_dst50, "cmr_t70_edge_density")
    if not d_cmr.empty:
        ax.plot(d_cmr["lag_h"], d_cmr["ctrl_mean"], color="#117864", lw=1.1, ls=":", label="Control (CMR-mean)")
    ax.legend(loc="upper left")

    # Panel (c): Global Transitivity & LCC Fraction
    ax = axes[1, 0]
    _decorate(ax, "(c) Global Transitivity & LCC Fraction ($r \\geq 0.7$)", "Topology Metric")
    for metric, col, lbl in (
        ("raw_t70_global_transitivity", "#C0392B", "Storm Transitivity"),
        ("raw_t70_lcc_fraction", "#E67E22", "Storm LCC Fraction"),
    ):
        d = _sub(sea_dst50, metric)
        if not d.empty:
            ax.plot(d["lag_h"], d["storm_mean"], color=col, lw=1.7, label=lbl)
            ax.fill_between(d["lag_h"], d["storm_ci95_lo"], d["storm_ci95_hi"], color=col, alpha=0.15)
            ax.plot(d["lag_h"], d["ctrl_mean"], color=col, lw=1.1, ls="--", alpha=0.75, label=lbl.replace("Storm", "Control"))
    ax.legend(loc="upper left", ncol=2, fontsize=7.0)

    # Panel (d): Cross-Latitude Normalized Density (High |MLAT|>=60 <-> Low |MLAT|<40)
    ax = axes[1, 1]
    _decorate(
        ax,
        "(d) Cross-Latitude Normalized Density ($|\\mathrm{MLAT}|\\geq 60^\\circ \\leftrightarrow <40^\\circ$)",
        "Normalized Density $\\rho_{HL}$",
    )
    for metric, col, lbl in (
        ("raw_t70_cross_lat_norm_density", PALETTE["storm"], "Storm (Raw)"),
        ("cmr_t70_cross_lat_norm_density", PALETTE["cmr"], "Storm (CMR-mean)"),
    ):
        d = _sub(sea_dst50, metric)
        if not d.empty:
            ax.plot(d["lag_h"], d["storm_mean"], color=col, lw=1.7, label=lbl)
            ax.fill_between(d["lag_h"], d["storm_ci95_lo"], d["storm_ci95_hi"], color=col, alpha=0.16)
    d_hl = _sub(sea_dst50, "raw_t70_cross_lat_norm_density")
    if not d_hl.empty:
        ax.plot(d_hl["lag_h"], d_hl["ctrl_mean"], color=PALETTE["control"], lw=1.4, ls="--", label="Control (Raw)")
        ax.fill_between(
            d_hl["lag_h"], d_hl["ctrl_ci95_lo"], d_hl["ctrl_ci95_hi"], color=PALETTE["control"], alpha=0.14
        )
    ax.legend(loc="upper left")

    # Panel (e): Threshold Sensitivity (r >= 0.6, 0.7, 0.8) & Secondary Dst <= -100 nT
    ax = axes[2, 0]
    _decorate(
        ax,
        f"(e) Threshold Sensitivity & Intense Storms (Dst ≤ −100 nT, N = {n_events_100})",
        "Edge Density $\\rho$ (Storm − Control)",
    )
    for metric, col, lbl in (
        ("raw_t60_edge_density", PALETTE["t60"], "$r \\geq 0.6$ (Dst ≤ −50)"),
        ("raw_t70_edge_density", PALETTE["t70"], "$r \\geq 0.7$ (Dst ≤ −50)"),
        ("raw_t80_edge_density", PALETTE["t80"], "$r \\geq 0.8$ (Dst ≤ −50)"),
    ):
        d = _sub(sea_dst50, metric)
        if not d.empty:
            ax.plot(d["lag_h"], d["diff_mean"], color=col, lw=1.6, label=lbl)
            ax.fill_between(d["lag_h"], d["diff_ci95_lo"], d["diff_ci95_hi"], color=col, alpha=0.12)
    if sea_dst100 is not None and not sea_dst100.empty:
        d100 = _sub(sea_dst100, "raw_t70_edge_density")
        if not d100.empty:
            ax.plot(d100["lag_h"], d100["diff_mean"], color=PALETTE["dst100"], lw=1.7, ls="--", label="$r \\geq 0.7$ (Dst ≤ −100)")
    ax.axhline(0, color="#444444", lw=0.7, ls=":")
    ax.set_xlabel("Lag Relative to Dst First Crossing (hours)")
    ax.legend(loc="upper left", fontsize=7.2)

    # Panel (f): Amplitude & Common-Mode Variance Fraction Diagnostic
    ax = axes[2, 1]
    _decorate(ax, "(f) $\\Delta H$ Amplitude & Global Common-Mode Variance Fraction", "Common-Mode EVR")
    d_cm = _sub(sea_dst50, "raw_cm_evr")
    if not d_cm.empty:
        ax.plot(d_cm["lag_h"], d_cm["storm_mean"], color=PALETTE["storm"], lw=1.7, label="Storm Common-Mode EVR")
        ax.fill_between(d_cm["lag_h"], d_cm["storm_ci95_lo"], d_cm["storm_ci95_hi"], color=PALETTE["storm"], alpha=0.16)
        ax.plot(d_cm["lag_h"], d_cm["ctrl_mean"], color=PALETTE["control"], lw=1.3, ls="--", label="Control Common-Mode EVR")
    ax2f = ax.twinx()
    ax2f.spines["top"].set_visible(False)
    d_amp = _sub(sea_dst50, "raw_dh_rms_median")
    if not d_amp.empty:
        ax2f.plot(d_amp["lag_h"], d_amp["storm_mean"], color="#7D3C98", lw=1.4, ls="-.", label="Storm Median $\\sigma(\\Delta H)$")
        ax2f.set_ylabel("Median 12h $\\sigma(\\Delta H)$ (nT)", color="#7D3C98")
        ax2f.tick_params(axis="y", colors="#7D3C98")
    ax.set_xlabel("Lag Relative to Dst First Crossing (hours)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2f.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2)

    fig.text(
        0.5,
        0.005,
        "Shaded regions: blue = disjoint far-pre baseline [−24, −15] h; amber = pre-crossing window [−3, −1] h; dashed line = first Dst threshold crossing (τ = 0 h). Error bands = 95% event-level bootstrap CIs.",
        ha="center",
        fontsize=7.6,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    return _save_fig(fig, out_dir, stem)


def plot_confounders_and_sensitivity(
    summary_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    lag_summary_df: pd.DataFrame | None,
    out_dir: Path,
    stem: str = "fig3_confounders_and_sensitivity",
) -> dict[str, str]:
    """Fig 3: Pre-crossing DiD forest plot, confounder attenuation, and 1-2h directed lag diagnostic."""
    apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))

    # Panel (a): Event-level Pre-Crossing Comparison (vs Quiet Control, vs At-Risk Control, & Train-Cond Residual)
    ax = axes[0]
    metric_order = [
        ("dst50_nonoverlap", "raw_t70_edge_density", "did", "Edge Density (Raw vs Quiet)"),
        ("dst50_nonoverlap", "cmr_t70_edge_density", "did", "Edge Density (CMR vs Quiet)"),
        ("dst50_nonoverlap_vs_at_risk", "raw_t70_edge_density", "pre_diff", "Edge Density (Raw vs At-Risk)"),
        ("dst50_nonoverlap", "raw_t70_edge_density_cond_resid", "did", "Edge Density (Cond. Resid.)"),
        ("dst50_nonoverlap", "raw_t70_global_transitivity", "did", "Transitivity (Raw vs Quiet)"),
        ("dst50_nonoverlap", "raw_t70_lcc_fraction", "did", "LCC Fraction (Raw vs Quiet)"),
        ("dst50_nonoverlap", "raw_t70_cross_lat_norm_density", "did", "Cross-Lat $\\rho_{HL}$ (Raw vs Quiet)"),
        ("dst50_nonoverlap", "cmr_t70_cross_lat_norm_density", "did", "Cross-Lat $\\rho_{HL}$ (CMR vs Quiet)"),
        ("dst50_nonoverlap_vs_at_risk", "raw_t70_cross_lat_norm_density", "pre_diff", "Cross-Lat $\\rho_{HL}$ (vs At-Risk)"),
        ("dst50_nonoverlap", "raw_t70_cross_lat_norm_density_cond_resid", "did", "Cross-Lat $\\rho_{HL}$ (Cond. Resid.)"),
        ("dst50_nonoverlap", "raw_t70_nightside_high_density", "did", "Nightside High $\\rho$ (Raw)"),
    ]
    y_pos = []
    y_labels = []
    for lbl_key, m_key, stat_kind, m_lbl in metric_order:
        r = summary_df[
            (summary_df["analysis_label"] == lbl_key) & (summary_df["metric"] == m_key)
        ]
        if r.empty:
            continue
        row = r.iloc[0]
        if stat_kind == "pre_diff":
            val = float(row["pre_diff_mean"])
            lo = float(row["pre_diff_ci95_lo"])
            hi = float(row["pre_diff_ci95_hi"])
            pval = float(row["pre_diff_perm_p"])
        else:
            val = float(row["did_mean"])
            lo = float(row["did_ci95_lo"])
            hi = float(row["did_ci95_hi"])
            pval = float(row["did_perm_p"])
        if not np.isfinite(val):
            continue
        y = len(y_pos)
        y_pos.append(y)
        y_labels.append(m_lbl)
        if "at_risk" in lbl_key:
            col = PALETTE["low"]
        elif m_key.endswith("_cond_resid"):
            col = PALETTE["cmr_cos"]
        elif m_key.startswith("cmr_"):
            col = PALETTE["cmr"]
        else:
            col = PALETTE["storm"]
        ax.errorbar(
            val,
            y,
            xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.4,
            capsize=2.5,
            markersize=4.5,
        )
        p_txt = f"p={pval:.3f}" if np.isfinite(pval) and pval >= 0.001 else "p<0.001"
        ax.annotate(
            p_txt,
            (hi, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=6.6,
            color="#333333",
        )
    ax.axvline(0, color="#222222", lw=0.8, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("Event-Level Effect (Storm − Control, ±95% Boot CI)")
    ax.set_title("(a) Pre-Crossing [−3, −1] Effects", loc="left")
    ax.grid(True, axis="x")

    # Panel (b): Confounder Control Attenuation
    ax = axes[1]
    model_order = [
        ("M0_unadjusted", "M0\nUnadj."),
        ("M1_dst_and_trend", "M1\n+Dst/Trend"),
        ("M2_plus_solar_wind", "M2\n+Solar Wind"),
        ("M3_plus_amplitude_cm", "M3\n+Amp/CM"),
    ]
    x_idx = np.arange(len(model_order))
    focus_metrics = [
        ("raw_t70_edge_density", PALETTE["storm"], "o-", "Edge Density (Raw)"),
        ("raw_t70_cross_lat_norm_density", PALETTE["low"], "s-", "Cross-Lat $\\rho_{HL}$ (Raw)"),
        ("cmr_t70_edge_density", PALETTE["cmr"], "^--", "Edge Density (CMR)"),
    ]
    sub_reg = reg_df[
        (reg_df["analysis_label"] == "dst50_nonoverlap")
        & (reg_df["outcome_type"] == "delta_pre_minus_far")
    ]
    for m_key, col, fmt, lbl in focus_metrics:
        ys, errs = [], []
        for m_name, _ in model_order:
            r = sub_reg[(sub_reg["metric"] == m_key) & (sub_reg["model"] == m_name)]
            if r.empty or not np.isfinite(r.iloc[0]["beta_storm"]):
                ys.append(np.nan)
                errs.append(np.nan)
            else:
                ys.append(float(r.iloc[0]["beta_storm"]))
                errs.append(1.96 * float(r.iloc[0]["se_cluster"]))
        ax.errorbar(x_idx, ys, yerr=errs, fmt=fmt, color=col, capsize=3, lw=1.5, markersize=5, label=lbl)
    ax.axhline(0, color="#222222", lw=0.8, ls="--")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([lbl for _, lbl in model_order])
    ax.set_ylabel("Adjusted Storm Effect $\\hat{\\beta}_{\\mathrm{storm}}$ (±95% CR1 CI)")
    ax.set_title("(b) Confounder Control Attenuation", loc="left")
    ax.grid(True, axis="y")
    ax.legend(loc="best", fontsize=7.1)

    # Panel (c): 1-2h Directed Lag Asymmetry Diagnostic (Non-Causal)
    ax = axes[2]
    if lag_summary_df is not None and not lag_summary_df.empty:
        lag_items = [
            ("raw_lag1_asym_mean_r", "Lag 1h $\\Delta\\bar{r}$ (Raw)"),
            ("raw_lag2_asym_mean_r", "Lag 2h $\\Delta\\bar{r}$ (Raw)"),
            ("cmr_lag1_asym_mean_r", "Lag 1h $\\Delta\\bar{r}$ (CMR)"),
            ("cmr_lag2_asym_mean_r", "Lag 2h $\\Delta\\bar{r}$ (CMR)"),
            ("raw_lag1_asym_dens_t50", "Lag 1h $\\Delta\\rho_{0.5}$ (Raw)"),
            ("cmr_lag1_asym_dens_t50", "Lag 1h $\\Delta\\rho_{0.5}$ (CMR)"),
        ]
        ly_pos, ly_lbl = [], []
        sub_l = lag_summary_df[lag_summary_df["analysis_label"] == "dst50_nonoverlap_lag"]
        for m_key, m_lbl in lag_items:
            r = sub_l[sub_l["metric"] == m_key]
            if r.empty or not np.isfinite(r.iloc[0]["pre_diff_mean"]):
                continue
            row = r.iloc[0]
            val = float(row["pre_diff_mean"])
            lo = float(row["pre_diff_ci95_lo"])
            hi = float(row["pre_diff_ci95_hi"])
            y = len(ly_pos)
            ly_pos.append(y)
            ly_lbl.append(m_lbl)
            col = PALETTE["cmr"] if m_key.startswith("cmr_") else PALETTE["high"]
            ax.errorbar(
                val,
                y,
                xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
                fmt="D",
                color=col,
                ecolor=col,
                elinewidth=1.4,
                capsize=2.5,
                markersize=4.5,
            )
        ax.axvline(0, color="#222222", lw=0.8, ls="--")
        ax.set_yticks(ly_pos)
        ax.set_yticklabels(ly_lbl)
        ax.invert_yaxis()
    ax.set_xlabel("Storm − Control Asymmetry ($H\\to L$ minus $L\\to H$)")
    ax.set_title("(c) 1–2h Lagged Precedence (Non-Causal)", loc="left")
    ax.grid(True, axis="x")

    fig.tight_layout(w_pad=2.2)
    return _save_fig(fig, out_dir, stem)


def plot_may2024_case_study(
    case_df: pd.DataFrame,
    snapshot_times: Sequence[tuple[pd.Timestamp, str]],
    out_dir: Path,
    stem: str = "fig4_may2024_case_study",
) -> dict[str, str]:
    """Fig 4: May 2024 G5 Superstorm multi-panel time series (SW, Dst, Raw/CMR topology, cross-lat)."""
    apply_pub_style()
    fig, axes = plt.subplots(4, 1, figsize=(11.0, 9.4), sharex=True)

    times = pd.to_datetime(case_df["time_start_utc"])

    def _mark_snaps(ax: plt.Axes, annotate: bool = False) -> None:
        for ts, tag in snapshot_times:
            ax.axvline(ts, color="#444444", lw=0.9, ls=":", alpha=0.85)
            if annotate:
                ylim = ax.get_ylim()
                ax.text(
                    ts,
                    ylim[1],
                    f" {tag}",
                    va="top",
                    ha="left",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#222222",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
                )

    # Panel (a): Solar wind Bz & Speed
    ax = axes[0]
    ax.plot(times, case_df["bz"], color="#1B9E77", lw=1.4, label="IMF $B_z$ GSM (nT)")
    ax.axhline(0, color="#666666", lw=0.6, ls="--")
    ax.set_ylabel("IMF $B_z$ (nT)", color="#1B9E77")
    ax.tick_params(axis="y", colors="#1B9E77")
    ax.set_title("(a) Solar Wind Driving: IMF $B_z$ and Flow Speed (May 2024 Superstorm)", loc="left")
    ax.grid(True)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(times, case_df["speed"], color="#D55E00", lw=1.3, ls="-.", label="SW Speed $V$ (km/s)")
    ax2.set_ylabel("Speed $V$ (km/s)", color="#D55E00")
    ax2.tick_params(axis="y", colors="#D55E00")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    _mark_snaps(ax, annotate=True)

    # Panel (b): Dst Index
    ax = axes[1]
    ax.plot(times, case_df["dst"], color=PALETTE["storm"], lw=1.8, label="Dst (nT)")
    ax.axhline(-50, color="#666666", lw=0.8, ls="--", label="−50 nT threshold")
    ax.axhline(-100, color="#999999", lw=0.8, ls=":", label="−100 nT threshold")
    ax.set_ylabel("Dst (nT)")
    ax.set_title("(b) Geomagnetic Storm Index Dst", loc="left")
    ax.grid(True)
    ax.legend(loc="lower left", ncol=3)
    _mark_snaps(ax)

    # Panel (c): Edge Density (0.6, 0.7, 0.8) Raw vs CMR & LCC
    ax = axes[2]
    ax.plot(times, case_df["raw_t60_edge_density"], color=PALETTE["t60"], lw=1.1, alpha=0.8, label="Raw $\\rho$ ($r\\geq 0.6$)")
    ax.plot(times, case_df["raw_t70_edge_density"], color=PALETTE["t70"], lw=1.8, label="Raw $\\rho$ ($r\\geq 0.7$)")
    ax.plot(times, case_df["raw_t80_edge_density"], color=PALETTE["t80"], lw=1.1, alpha=0.85, label="Raw $\\rho$ ($r\\geq 0.8$)")
    ax.plot(times, case_df["cmr_t70_edge_density"], color=PALETTE["cmr"], lw=1.7, ls="--", label="CMR-mean $\\rho$ ($r\\geq 0.7$)")
    ax.plot(times, case_df["raw_t70_lcc_fraction"], color="#2C3E50", lw=1.1, ls=":", label="Raw LCC ($r\\geq 0.7$)")
    ax.set_ylabel("Density / LCC")
    ax.set_title("(c) Network Edge Density (Threshold & Common-Mode Removal Sensitivity) and LCC", loc="left")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=3, fontsize=7.2)
    _mark_snaps(ax)

    # Panel (d): Cross-Latitude Normalized Density & Common-Mode EVR
    ax = axes[3]
    ax.plot(times, case_df["raw_t70_cross_lat_norm_density"], color=PALETTE["storm"], lw=1.8, label="Raw Cross-Lat $\\rho_{HL}$")
    ax.plot(times, case_df["cmr_t70_cross_lat_norm_density"], color=PALETTE["cmr"], lw=1.6, ls="--", label="CMR-mean Cross-Lat $\\rho_{HL}$")
    if "raw_t70_nightside_high_density" in case_df.columns:
        ax.plot(times, case_df["raw_t70_nightside_high_density"], color=PALETTE["high"], lw=1.2, alpha=0.85, label="Raw Nightside High $\\rho$")
    ax.plot(times, case_df["raw_cm_evr"], color="#7D3C98", lw=1.3, ls="-.", label="Common-Mode EVR")
    ax.set_ylabel("Density / EVR")
    ax.set_title("(d) Cross-Latitude Coupling ($\\rho_{HL}$), Nightside High-Lat Density, and Common-Mode EVR", loc="left")
    ax.set_xlabel("UTC Time (interval start, May 2024)")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    _mark_snaps(ax)

    fig.tight_layout(w_pad=2.2)
    return _save_fig(fig, out_dir, stem)
