"""Generate publication-quality English PDF and PNG figures (300 DPI).

Figures written to <work_root>/figures:
  fig1_network_map_and_coverage.pdf / .png
  fig2_superposed_epoch_primary.pdf / .png
  fig3_sensitivity_and_decomp.pdf / .png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from config import (
    BASELINE_WINDOW,
    DEFAULT_WORK_ROOT,
    EQUINOX_MONTHS,
    LATE_POST_WINDOW,
    POST_WINDOW,
    PRE_WINDOW,
    STRICT_POST_WINDOW,
)

# Publication typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_SUB = "#D55E00"      # Vermilion
C_CTRL = "#0072B2"     # Blue
C_DIFF = "#009E73"     # Bluish green
C_ACC = "#CC79A7"      # Reddish purple
C_SKY = "#56B4E9"      # Sky blue
C_GOLD = "#E69F00"     # Orange-gold
C_GRAY = "#555555"


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1(meta_dir: Path, res_dir: Path, fig_dir: Path) -> None:
    st_df = pd.read_csv(meta_dir / "station_metadata.csv")
    qual_df = pd.read_csv(meta_dir / "data_quality_summary.csv")
    ev_df = pd.read_csv(res_dir / "events_and_controls_utc.csv")
    ev_m = ev_df[ev_df["matched"] == True]  # noqa: E712

    fig = plt.figure(figsize=(12.2, 5.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.08, 1.22], height_ratios=[3.2, 1.15], wspace=0.40, hspace=0.36)

    # Panel A: Polar azimuthal equidistant projection (full 360-deg Northern Hemisphere)
    ax_map = fig.add_subplot(gs[:, 0], projection="polar")
    ax_map.set_theta_zero_location("S")  # 0 deg lon (Greenwich) at bottom -> N. America left, Europe/Asia right
    ax_map.set_theta_direction(1)
    ax_map.set_thetamin(0)
    ax_map.set_thetamax(360)

    band_colors = {
        "High-lat (>=60N)": C_SUB,
        "Sub-auroral (50-60N)": C_CTRL,
        "Mid-lat (<50N)": C_DIFF,
    }
    band_markers = {
        "High-lat (>=60N)": "o",
        "Sub-auroral (50-60N)": "s",
        "Mid-lat (<50N)": "^",
    }

    # Custom tiny label offsets (dtheta_deg, dr_deg) for crowded Nordic/UK/Alaska pairs
    label_offsets = {
        "THL": (-10, 3.0),
        "RES": (-14, 3.2),
        "HRN": (-12, -3.0),
        "GDH": (-6, 3.8),
        "BJN": (14, -2.2),
        "BRW": (-8, -3.2),
        "YKC": (7, -3.2),
        "FCC": (-6, 3.5),
        "KIR": (13, -1.8),
        "CMO": (10, -2.5),
        "LRV": (-11, 2.2),
        "LYC": (13, 1.5),
        "SIT": (8, 3.0),
        "LER": (-12, -2.8),
        "NUR": (10, 2.5),
        "UPS": (-9, 3.4),
        "OTT": (-5, 3.8),
        "SHU": (-9, 3.2),
        "ESK": (-11, 2.5),
        "NVS": (4, 3.6),
        "BOU": (-4, 3.6),
        "NGK": (9, 3.4),
        "CLF": (-9, 3.8),
        "MMB": (5, 3.6),
    }

    for band in ["High-lat (>=60N)", "Sub-auroral (50-60N)", "Mid-lat (<50N)"]:
        sub = st_df[st_df["lat_band"] == band]
        theta = np.deg2rad(np.mod(sub["geog_lon_deg"].to_numpy(), 360.0))
        r = 90.0 - sub["geog_lat_deg"].to_numpy()
        ax_map.scatter(
            theta, r,
            s=48, c=band_colors[band], marker=band_markers[band],
            edgecolors="white", linewidths=0.7, zorder=5, label=f"{band} (n={len(sub)})",
        )
        for _, row in sub.iterrows():
            code = row["obs_code"]
            dth, dr = label_offsets.get(code, (4, 2.5))
            ax_map.text(
                np.deg2rad(np.mod(row["geog_lon_deg"] + dth, 360.0)),
                90.0 - row["geog_lat_deg"] + dr,
                code,
                fontsize=6.8, fontweight="bold", color="#1a1a1a",
                ha="center", va="center", zorder=6,
            )

    ax_map.set_ylim(0, 56)
    ax_map.set_yticks([10, 20, 30, 40, 50])
    ax_map.set_yticklabels(["80°N", "70°N", "60°N", "50°N", "40°N"], fontsize=7.2, color="#555555")
    ax_map.set_rlabel_position(135)
    ax_map.set_xticks(np.deg2rad([0, 60, 120, 180, 240, 300]))
    ax_map.set_xticklabels(["0°", "60°E", "120°E", "180°", "120°W", "60°W"], fontsize=7.8)
    ax_map.grid(color="#cccccc", linestyle="--", linewidth=0.6)
    ax_map.set_title("A. 24 WDC Edinburgh Magnetometer Stations (2022)\nGeographic coordinates; color = IGRF-13 dipole MLAT band", pad=18)
    ax_map.legend(loc="lower center", bbox_to_anchor=(0.5, -0.20), ncol=1, frameon=True, framealpha=0.95)

    # Panel B: Monthly completeness heatmap
    ax_hm = fig.add_subplot(gs[0, 1])
    # Sort stations by dipole mlat descending
    order_codes = st_df.sort_values("igrf13_dipole_mlat_deg", ascending=False)["obs_code"].tolist()
    q_idx = qual_df.set_index("obs_code").loc[order_codes]
    m_cols = [f"m{m:02d}_pct" for m in range(1, 13)]
    mat = q_idx[m_cols].to_numpy(dtype=float)

    im = ax_hm.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100, interpolation="nearest")
    ax_hm.set_yticks(np.arange(len(order_codes)))
    ax_hm.set_yticklabels(order_codes, fontsize=6.8)
    ax_hm.set_xticks(np.arange(12))
    ax_hm.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=7.8)
    ax_hm.set_title("B. 2022 Monthly Data Completeness (% valid 1-min H)", pad=8)
    cbar = fig.colorbar(im, ax=ax_hm, pad=0.02, fraction=0.04)
    cbar.set_label("Valid minutes (%)", fontsize=8)
    ax_hm.spines["top"].set_visible(True)
    ax_hm.spines["right"].set_visible(True)

    # Panel C: Monthly matched SOPHIE isolated substorm counts
    ax_bar = fig.add_subplot(gs[1, 1])
    mc = ev_m["month"].value_counts().reindex(range(1, 13), fill_value=0)
    bar_colors = [C_GOLD if m in EQUINOX_MONTHS else C_CTRL for m in range(1, 13)]
    bars = ax_bar.bar(np.arange(1, 13), mc.to_numpy(), color=bar_colors, edgecolor="white", linewidth=0.6)
    for b, val in zip(bars, mc.to_numpy()):
        ax_bar.text(b.get_x() + b.get_width() / 2.0, val + 1.5, str(int(val)), ha="center", va="bottom", fontsize=7.2)
    ax_bar.set_xticks(np.arange(1, 13))
    ax_bar.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=7.8)
    ax_bar.set_ylabel("Matched events")
    ax_bar.set_ylim(0, max(mc.to_numpy()) * 1.22)
    ax_bar.set_title(f"C. Matched Isolated SOPHIE Onsets in 2022 (N={len(ev_m)}; gold = Mar/Sep equinoxes)", pad=6)
    ax_bar.grid(axis="y", color="#e0e0e0", linestyle="--", linewidth=0.6)

    save_fig(fig, fig_dir, "fig1_network_map_and_coverage")


def make_fig2(res_dir: Path, fig_dir: Path) -> None:
    curves = pd.read_csv(res_dir / "superposed_curves_1min.csv")
    did_df = pd.read_csv(res_dir / "grouped_did_summary.csv")
    boots = np.load(res_dir / "primary_bootstrap_dists.npz")

    prim = did_df[did_df["scenario"] == "PRIMARY_dH_causal_r>=0.7_full2022"].set_index("contrast")
    n_ev = int(prim.loc["post_+5_+15_vs_base_-55_-35", "n_events"])
    n_cl = int(prim.loc["post_+5_+15_vs_base_-55_-35", "n_event_dates"])

    fig = plt.figure(figsize=(13.4, 8.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.48, 1.05], height_ratios=[2.25, 1.15, 1.65], wspace=0.42, hspace=0.58)

    lags = curves["lag_min"].to_numpy()

    # Panel A: Superposed Epoch Density (Substorm vs Matched Control)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axvspan(BASELINE_WINDOW[0], BASELINE_WINDOW[1], color="#dddddd", alpha=0.50, label="Base [-55,-35]")
    ax_a.axvspan(PRE_WINDOW[0], PRE_WINDOW[1], color="#fce8b2", alpha=0.52, label="Pre [-15,-5]")
    ax_a.axvspan(POST_WINDOW[0], POST_WINDOW[1], color="#f4cccc", alpha=0.52, label="Post [+5,+15]")
    ax_a.axvspan(LATE_POST_WINDOW[0], LATE_POST_WINDOW[1], color="#d9ead3", alpha=0.35, label="Late [+20,+35]")
    ax_a.axvspan(STRICT_POST_WINDOW[0], STRICT_POST_WINDOW[1], color="#cfe2f3", alpha=0.35, label="Strict [+31,+45]")
    ax_a.axvline(0, color="#222222", linestyle="--", linewidth=1.1)

    ax_a.fill_between(lags, curves["dH_r07_sub_ci95_lo"], curves["dH_r07_sub_ci95_hi"], color=C_SUB, alpha=0.22)
    ax_a.plot(lags, curves["dH_r07_sub_mean"], color=C_SUB, linewidth=2.0, label="Substorm")
    ax_a.fill_between(lags, curves["dH_r07_ctrl_ci95_lo"], curves["dH_r07_ctrl_ci95_hi"], color=C_CTRL, alpha=0.20)
    ax_a.plot(lags, curves["dH_r07_ctrl_mean"], color=C_CTRL, linewidth=1.8, linestyle="-.", label="Control")

    ax_a.set_xlim(-60, 60)
    y_lo = min(float(curves["dH_r07_sub_ci95_lo"].min()), float(curves["dH_r07_ctrl_ci95_lo"].min()))
    y_hi = max(float(curves["dH_r07_sub_ci95_hi"].max()), float(curves["dH_r07_ctrl_ci95_hi"].max()))
    ax_a.set_ylim(y_lo - 0.001, y_hi + 0.0065)
    ax_a.set_ylabel("Effective edge density D(τ)\n(causal 30-min ΔH, r ≥ 0.7)")
    ax_a.set_title(f"A. Superposed Epoch Density (N={n_ev}, {n_cl} UTC dates)", pad=8)
    ax_a.grid(color="#e5e5e5", linestyle="--", linewidth=0.6)
    ax_a.legend(loc="upper center", ncol=4, frameon=True, framealpha=0.92, fontsize=6.9, columnspacing=0.9)

    # Panel A2 (Timeline strip): Explicit causal trailing 30-min window span & overlap diagram
    ax_ov = fig.add_subplot(gs[1, 0])
    spans = [
        ("Base [-55,-35] | ΔH [-84,-35]", -84, -35, -55, -35, "#888888"),
        ("Pre [-15,-5] | ΔH [-44,-5] (0% post)", -44, -5, -15, -5, C_GOLD),
        ("Post [+5,+15] | ΔH [-24,+15] (20–53%)", -24, 15, 5, 15, C_SUB),
        ("Late [+20,+35] | ΔH [-9,+35] (70–100%)", -9, 35, 20, 35, C_DIFF),
        ("Strict [+31,+45] | ΔH [+2,+45] (100%)", 2, 45, 31, 45, C_CTRL),
    ]
    for y_i, (lbl, d_lo, d_hi, e_lo, e_hi, col) in enumerate(spans):
        ax_ov.barh(y_i, d_hi - d_lo, left=d_lo, height=0.52, color=col, alpha=0.25, edgecolor=col, linewidth=0.9)
        ax_ov.barh(y_i, e_hi - e_lo, left=e_lo, height=0.52, color=col, alpha=0.82, edgecolor=col, linewidth=0.9)
    ax_ov.axvline(0, color="#222222", linestyle="--", linewidth=1.0)
    ax_ov.set_xlim(-90, 60)
    ax_ov.set_yticks(range(len(spans)))
    ax_ov.set_yticklabels([s[0] for s in spans], fontsize=6.8)
    ax_ov.invert_yaxis()
    ax_ov.set_xlabel("Minutes from onset (light = causal ΔH span; dark = eval lags)", fontsize=7.6)
    ax_ov.set_title("B. Causal 30-Min Trailing Window Support & Overlap", fontsize=9.2, pad=5)
    ax_ov.grid(axis="x", color="#ececec", linestyle="--", linewidth=0.5)

    # Panel C (bottom-left): Paired Substorm - Control Difference Curve
    ax_b = fig.add_subplot(gs[2, 0])
    ax_b.axvspan(BASELINE_WINDOW[0], BASELINE_WINDOW[1], color="#dddddd", alpha=0.45)
    ax_b.axvspan(PRE_WINDOW[0], PRE_WINDOW[1], color="#fce8b2", alpha=0.48)
    ax_b.axvspan(POST_WINDOW[0], POST_WINDOW[1], color="#f4cccc", alpha=0.48)
    ax_b.axvspan(LATE_POST_WINDOW[0], LATE_POST_WINDOW[1], color="#d9ead3", alpha=0.32)
    ax_b.axvspan(STRICT_POST_WINDOW[0], STRICT_POST_WINDOW[1], color="#cfe2f3", alpha=0.32)
    ax_b.axvline(0, color="#222222", linestyle="--", linewidth=1.1)
    ax_b.axhline(0, color="#666666", linestyle=":", linewidth=0.9)

    base_diff = float(np.mean(curves.loc[(curves["lag_min"] >= -55) & (curves["lag_min"] <= -35), "dH_r07_diff_mean"]))
    ax_b.axhline(base_diff, color=C_GRAY, linestyle="--", linewidth=0.9, label=f"Baseline mean diff ({base_diff:+.4f})")
    ax_b.fill_between(lags, curves["dH_r07_diff_ci95_lo"], curves["dH_r07_diff_ci95_hi"], color=C_DIFF, alpha=0.25)
    ax_b.plot(lags, curves["dH_r07_diff_mean"], color=C_DIFF, linewidth=2.0, label="Substorm − Control (95% cluster CI)")

    ax_b.set_xlim(-60, 60)
    ax_b.set_ylim(-0.015, 0.015)
    ax_b.set_xlabel("Lag τ relative to SOPHIE expansion onset (completed UTC minute)")
    ax_b.set_ylabel("ΔD(τ) = D_sub − D_ctrl")
    ax_b.set_title("C. Paired Substorm Minus Matched-Control Density", pad=6)
    ax_b.grid(color="#e5e5e5", linestyle="--", linewidth=0.6)
    ax_b.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel D (right column): Cluster Bootstrap Distributions of DiD (Pre, Post, Late Post, Strict Post)
    ax_c = fig.add_subplot(gs[:, 1])
    boot_specs = [
        ("Pre [-15, -5]\n(Primary)", "pre_-15_-5_vs_base_-55_-35", boots["boot_pre"], C_GOLD, 3.0),
        ("Post [+5, +15]\n(Primary)", "post_+5_+15_vs_base_-55_-35", boots["boot_post"], C_SUB, 2.0),
        ("Late [+20, +35]\n(Exploratory)", "late_post_+20_+35_vs_base_-55_-35", boots["boot_latepost"], C_DIFF, 1.0),
        ("Strict [+31, +45]\n(100% post)", "strict_post_+31_+45_vs_base_-55_-35", boots["boot_strictpost"], C_CTRL, 0.0),
    ]
    ax_c.axvline(0, color="#222222", linestyle="--", linewidth=1.1)

    for lbl, key, arr, col, y0 in boot_specs:
        row = prim.loc[key]
        hist, edges = np.histogram(arr, bins=30, density=True)
        hist = hist / np.max(hist) * 0.45
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax_c.fill_between(centers, y0, y0 + hist, color=col, alpha=0.35, edgecolor=col, linewidth=1.0)
        ax_c.plot([row["did_ci95_lo"], row["did_ci95_hi"]], [y0 - 0.08, y0 - 0.08], color=col, linewidth=2.5)
        ax_c.scatter([row["did_mean"]], [y0 - 0.08], color=col, s=38, zorder=6, edgecolors="white", linewidths=0.7)
        p_txt = "0/2000" if row["did_p_two_sided"] == 0.0 else f"{row['did_p_two_sided']:.4f}"
        ax_c.text(
            row["did_mean"], y0 + 0.50,
            f"DiD = {row['did_mean']:+.4f} [{row['did_ci95_lo']:+.4f}, {row['did_ci95_hi']:+.4f}] (boot p={p_txt})",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1a1a1a",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=col, alpha=0.92, linewidth=0.8),
        )

    ax_c.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax_c.set_yticklabels([b[0] for b in reversed(boot_specs)], fontsize=8.0)
    ax_c.set_ylim(-0.32, 3.92)
    ax_c.set_xlabel("Difference-in-Differences (DiD) vs Baseline [-55, -35]")
    ax_c.set_title("D. Event-Date Cluster Bootstrap (B=2,000)", pad=8)
    ax_c.grid(axis="x", color="#e5e5e5", linestyle="--", linewidth=0.6)

    save_fig(fig, fig_dir, "fig2_superposed_epoch_primary")


def make_fig3(res_dir: Path, fig_dir: Path) -> None:
    curves = pd.read_csv(res_dir / "superposed_curves_1min.csv")
    did_df = pd.read_csv(res_dir / "grouped_did_summary.csv")
    paired_h_dh = pd.read_csv(res_dir / "paired_H_vs_dH_comparison.csv").set_index("contrast")
    lags = curves["lag_min"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
    plt.subplots_adjust(wspace=0.30, hspace=0.36)

    # Panel A: Forest plot of Threshold, Star-gap, Resolution, Subgroup & Fixed-Station sensitivities
    ax_a = axes[0, 0]
    sml_rows = [s for s in did_df["scenario"].unique() if s.startswith("SUBGROUP_strong_SML") or s.startswith("SUBGROUP_moderate_SML")]
    forest_specs = [
        ("PRIMARY_dH_causal_r>=0.7_full2022", "Primary: ΔH, r ≥ 0.7 (Full 2022)"),
        ("SENS_dH_exclude_sophie_star_pm90m", "Excl. SOPHIE '*' gap (±90m)"),
        ("SENS_dH_causal_r>=0.5", "Threshold: r ≥ 0.5"),
        ("SENS_dH_causal_r>=0.6", "Threshold: r ≥ 0.6"),
        ("SENS_dH_causal_r>=0.8", "Threshold: r ≥ 0.8"),
        ("SENS_dH_causal_abs_r>=0.7", "Unsigned: |r| ≥ 0.7"),
        ("SENS_dH_fixed_common_stations_r>=0.7", "Fixed common station set"),
        ("SENS_dH_causal_5min_resolution_r>=0.7", "5-min lag resolution"),
        ("SENS_H_level_causal_r>=0.7", "Level signal H (r ≥ 0.7)"),
        ("SUBGROUP_equinox_Mar_Sep_2022", "Equinox subset (Mar & Sep)"),
        ("SUBGROUP_other_months_2022", "Non-equinox months"),
    ]
    for s in sml_rows:
        lbl = "Strong |ΔSML| (≥ median)" if "strong" in s else "Moderate |ΔSML| (< median)"
        forest_specs.append((s, lbl))

    ax_a.axvline(0, color="#333333", linestyle="--", linewidth=1.0)
    y_pos = np.arange(len(forest_specs))
    for i, (sc, lbl) in enumerate(forest_specs):
        sub_sc = did_df[did_df["scenario"] == sc].set_index("contrast")
        if "pre_-15_-5_vs_base_-55_-35" not in sub_sc.index:
            continue
        r_pre = sub_sc.loc["pre_-15_-5_vs_base_-55_-35"]
        r_post = sub_sc.loc["post_+5_+15_vs_base_-55_-35"]
        ax_a.errorbar(
            r_pre["did_mean"], i - 0.16,
            xerr=[[r_pre["did_mean"] - r_pre["did_ci95_lo"]], [r_pre["did_ci95_hi"] - r_pre["did_mean"]]],
            fmt="o", color=C_GOLD, markersize=4.3, elinewidth=1.3, capsize=2.3,
            label="Pre [-15, -5] DiD" if i == 0 else None,
        )
        ax_a.errorbar(
            r_post["did_mean"], i + 0.16,
            xerr=[[r_post["did_mean"] - r_post["did_ci95_lo"]], [r_post["did_ci95_hi"] - r_post["did_mean"]]],
            fmt="s", color=C_SUB, markersize=4.3, elinewidth=1.3, capsize=2.3,
            label="Post [+5, +15] DiD" if i == 0 else None,
        )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([x[1] for x in forest_specs], fontsize=7.4)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("DiD in Effective Edge Density (95% cluster-bootstrap CI)")
    ax_a.set_title("A. Sensitivity & Subgroup Forest Plot", pad=7)
    ax_a.grid(axis="x", color="#e5e5e5", linestyle="--", linewidth=0.6)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel B: Same-axis DiD(tau) comparison of Level H vs First-Difference ΔH (identical N=488 events)
    ax_b = axes[0, 1]
    ax_b.axvspan(PRE_WINDOW[0], PRE_WINDOW[1], color="#fce8b2", alpha=0.42)
    ax_b.axvspan(POST_WINDOW[0], POST_WINDOW[1], color="#f4cccc", alpha=0.42)
    ax_b.axvline(0, color="#222222", linestyle="--", linewidth=1.0)
    ax_b.axhline(0, color="#555555", linestyle=":", linewidth=0.9)

    ax_b.fill_between(lags, curves["H_level_r07_did_curve_ci95_lo"], curves["H_level_r07_did_curve_ci95_hi"], color=C_CTRL, alpha=0.20)
    ax_b.plot(lags, curves["H_level_r07_did_curve_mean"], color=C_CTRL, linewidth=2.1, label="Level H: DiD(τ) (bay/trend sensitive)")
    ax_b.fill_between(lags, curves["dH_r07_did_curve_ci95_lo"], curves["dH_r07_did_curve_ci95_hi"], color=C_SUB, alpha=0.22)
    ax_b.plot(lags, curves["dH_r07_did_curve_mean"], color=C_SUB, linewidth=2.1, label="First-diff ΔH: DiD(τ) (primary)")

    p_pre = paired_h_dh.loc["pre_-15_-5_vs_base_-55_-35"]
    p_post = paired_h_dh.loc["post_+5_+15_vs_base_-55_-35"]
    ax_b.text(
        -58, 0.038,
        f"Paired (H − ΔH) DiD (same N={int(p_post['n_events'])}):\n"
        f"  Pre [-15,-5]: {p_pre['paired_H_minus_dH_did_mean']:+.4f} [{p_pre['paired_H_minus_dH_ci95_lo']:+.4f}, {p_pre['paired_H_minus_dH_ci95_hi']:+.4f}]\n"
        f"  Post [+5,+15]: {p_post['paired_H_minus_dH_did_mean']:+.4f} [{p_post['paired_H_minus_dH_ci95_lo']:+.4f}, {p_post['paired_H_minus_dH_ci95_hi']:+.4f}]",
        fontsize=7.0, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#999999", alpha=0.92),
    )

    ax_b.set_xlim(-60, 60)
    ax_b.set_ylim(-0.022, 0.056)
    ax_b.set_xlabel("Lag τ relative to onset UTC (min)")
    ax_b.set_ylabel("Baseline-referenced DiD(τ) (r ≥ 0.7)")
    ax_b.set_title("B. Opposite Sign on Same Axis: Level H vs First-Diff ΔH", pad=7)
    ax_b.grid(color="#e5e5e5", linestyle="--", linewidth=0.6)
    ax_b.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel C: Geomagnetic Dipole Latitude-Band Edge Decomposition
    ax_c = axes[1, 0]
    ax_c.axvline(0, color="#222222", linestyle="--", linewidth=1.0)
    ax_c.axhline(0, color="#666666", linestyle=":", linewidth=0.9)
    band_plot_specs = [
        ("High_High", "High–High (≥60°N)", C_SUB, "-"),
        ("High_Sub", "High–Sub-auroral", C_GOLD, "-"),
        ("Sub_Sub", "Sub–Sub (50–60°N)", C_CTRL, "-"),
        ("Mid_any", "Mid-lat involving (<50°N)", C_DIFF, "-"),
    ]
    for bkey, blbl, bcol, bls in band_plot_specs:
        diff_band = curves[f"dH_band_{bkey}_sub_mean"] - curves[f"dH_band_{bkey}_ctrl_mean"]
        ax_c.plot(lags, diff_band, color=bcol, linestyle=bls, linewidth=1.9, label=blbl)
    ax_c.set_xlim(-60, 60)
    ax_c.set_ylim(-0.038, 0.028)
    ax_c.set_xlabel("Lag τ relative to onset UTC (min)")
    ax_c.set_ylabel("Paired ΔD(τ) = D_sub − D_ctrl (r ≥ 0.7)")
    ax_c.set_title("C. Dipole Latitude-Band Pair Decomposition (Sub − Ctrl)", pad=7)
    ax_c.grid(color="#e5e5e5", linestyle="--", linewidth=0.6)
    ax_c.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel D: Causal Trailing vs Centered Non-Causal 30-min Window Diagnostic
    ax_d = axes[1, 1]
    ax_d.axvspan(PRE_WINDOW[0], PRE_WINDOW[1], color="#fce8b2", alpha=0.45)
    ax_d.axvspan(POST_WINDOW[0], POST_WINDOW[1], color="#f4cccc", alpha=0.45)
    ax_d.axvline(0, color="#222222", linestyle="--", linewidth=1.0)
    ax_d.fill_between(lags, curves["dH_r07_sub_ci95_lo"], curves["dH_r07_sub_ci95_hi"], color=C_SUB, alpha=0.18)
    ax_d.plot(lags, curves["dH_r07_sub_mean"], color=C_SUB, linewidth=2.0, label="Causal trailing [τ−29, τ] (Sub)")
    ax_d.fill_between(lags, curves["dH_centered_r07_sub_ci95_lo"], curves["dH_centered_r07_sub_ci95_hi"], color=C_ACC, alpha=0.18)
    ax_d.plot(lags, curves["dH_centered_r07_sub_mean"], color=C_ACC, linewidth=2.0, linestyle="-.", label="Non-causal centered [τ−15, τ+14] (Sub)")
    ax_d.plot(lags, curves["dH_r07_ctrl_mean"], color=C_CTRL, linewidth=1.3, linestyle=":", label="Causal trailing (Control)")
    ax_d.set_xlim(-60, 60)
    ax_d.set_ylim(0.051, 0.0725)
    ax_d.set_xlabel("Lag τ relative to onset UTC (min)")
    ax_d.set_ylabel("Effective edge density D(τ) (ΔH, r ≥ 0.7)")
    ax_d.set_title("D. Window Alignment Diagnostic: Causal vs Centered 30-Min", pad=7)
    ax_d.grid(color="#e5e5e5", linestyle="--", linewidth=0.6)
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    save_fig(fig, fig_dir, "fig3_sensitivity_and_decomp")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    args = parser.parse_args()

    meta_dir = args.work_root / "metadata"
    res_dir = args.work_root / "results"
    fig_dir = args.work_root / "figures"

    make_fig1(meta_dir, res_dir, fig_dir)
    make_fig2(res_dir, fig_dir)
    make_fig3(res_dir, fig_dir)
    print(f"[04_make_figures] Generated 3 PDF/PNG figure pairs in {fig_dir}")


if __name__ == "__main__":
    main()
