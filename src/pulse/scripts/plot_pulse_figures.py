#!/usr/bin/env python3
"""Generate publication-quality vector PDF and 300 dpi PNG figures for the
SuperMAG northward-IMF dynamic pressure pulse synchronization study.

Outputs (saved in study/pulse/figures/):
  - pulse_synchrony_summary.pdf & pulse_synchrony_summary.png (300 dpi)
  - pulse_network_snapshot_event01.pdf & pulse_network_snapshot_event01.png (300 dpi)
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

PULSE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = PULSE_DIR / "figures"


def plot_summary_multipanel() -> None:
    with (PULSE_DIR / "pulse_epoch_curves.csv").open("r", encoding="utf-8") as f:
        ep_rows = list(csv.DictReader(f))
    with (PULSE_DIR / "pulse_per_event_results.csv").open("r", encoding="utf-8") as f:
        ev_rows = [r for r in csv.DictReader(f) if r["status"] == "VALID"]
    with (PULSE_DIR / "pulse_summary_metrics.csv").open("r", encoding="utf-8") as f:
        sum_map = {r["metric"]: r for r in csv.DictReader(f)}

    taus = np.array([int(r["tau_min"]) for r in ep_rows])
    dynp_med = np.array([float(r["omni_dynp_median_nPa"]) for r in ep_rows])
    dynp_p25 = np.array([float(r["omni_dynp_p25_nPa"]) for r in ep_rows])
    dynp_p75 = np.array([float(r["omni_dynp_p75_nPa"]) for r in ep_rows])

    main_m = np.array([float(r["main_dN_r07_mean"]) for r in ep_rows])
    main_p25 = np.array([float(r["main_dN_r07_p25"]) for r in ep_rows])
    main_p75 = np.array([float(r["main_dN_r07_p75"]) for r in ep_rows])
    cm_m = np.array([float(r["cm_removed_r07_mean"]) for r in ep_rows])
    drop_m = np.array([float(r["drop_max_min_r07_j16_mean"]) for r in ep_rows])
    nez_m = np.array([float(r["nez_vec_r07_mean"]) for r in ep_rows])
    surr_m = np.array([float(r["surr_circ_r07_mean"]) for r in ep_rows])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(13.6, 8.6), constrained_layout=True)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.05], width_ratios=[1.25, 1.0])

    # Panel (a): Superposed epoch (nested OMNI Pdyn strip + Density curves)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[0.36, 1.0], hspace=0.06)
    ax_p = fig.add_subplot(gs_a[0])
    ax_a = fig.add_subplot(gs_a[1], sharex=ax_p)

    # OMNI dynamic pressure strip
    ax_p.fill_between(taus, dynp_p25, dynp_p75, color="#93C5FD", alpha=0.40, label="OMNI $P_{\\mathrm{dyn}}$ IQR")
    ax_p.plot(taus, dynp_med, color="#1E3A8A", lw=1.6, label="OMNI $P_{\\mathrm{dyn}}$ median")
    ax_p.axvline(0, color="#DC2626", lw=1.1, ls="--")
    ax_p.axvspan(-10, -5, color="#E2E8F0", alpha=0.55)
    ax_p.axvspan(3, 8, color="#FEF3C7", alpha=0.65)
    ax_p.set_ylabel("$P_{\\mathrm{dyn}}$ (nPa)", fontsize=8.0)
    ax_p.tick_params(axis="x", labelbottom=False)
    ax_p.grid(True, color="#E2E8F0", lw=0.5, ls=":")
    ax_p.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.9)
    ax_p.set_title("(a) Superposed Epoch Analysis (N = 36 Valid Northward-IMF Pressure Pulses)", fontweight="bold", loc="left", fontsize=9.8)

    # Network density trajectories
    ax_a.axvspan(-10, -5, color="#E2E8F0", alpha=0.55, label="Pre window [-10, -5]")
    ax_a.axvspan(3, 8, color="#FEF3C7", alpha=0.65, label="Early-post [+3, +8]")
    ax_a.axvline(0, color="#DC2626", lw=1.1, ls="--", label="Pulse onset $t_0$")
    ax_a.fill_between(taus, main_p25, main_p75, color="#BFDBFE", alpha=0.45, label="Main $\\Delta N$ IQR")
    ax_a.plot(taus, main_m, color="#1D4ED8", lw=2.2, label="Main $\\Delta N$ ($r\\geq 0.7$)")
    ax_a.plot(taus, drop_m, color="#059669", lw=1.7, ls="-.", label="Drop-max-minute ($r\\geq 0.7$)")
    ax_a.plot(taus, cm_m, color="#D97706", lw=1.8, ls="--", label="Common-mode removed")
    ax_a.plot(taus, nez_m, color="#7C3AED", lw=1.4, ls="-", alpha=0.85, label="3-comp NEZ vector")
    ax_a.plot(taus, surr_m, color="#475569", lw=1.4, ls=":", label="Circular-shift surrogate")
    ax_a.set_xlim(-15, 25)
    ax_a.set_ylim(0.0, max(float(np.max(main_p75)) * 1.15, 0.25))
    ax_a.set_xlabel("Time Relative to Pressure Pulse Onset $t_0$ (minutes)")
    ax_a.set_ylabel("Network Density $D(\\tau)$")
    ax_a.grid(True, color="#E2E8F0", lw=0.5, ls=":")
    ax_a.legend(loc="upper left", fontsize=7.1, ncol=2, frameon=True, framealpha=0.92)

    # Panel (b): Event-level paired Pre vs Post scatter (Main dN r>=0.7)
    ax_b = fig.add_subplot(gs[0, 1])
    kind_styles = {
        "SSC": ("o", "#1D4ED8", "SSC"),
        "SI": ("s", "#059669", "SI"),
        "N/A": ("^", "#D97706", "N/A"),
    }
    pre_all = np.array([float(r["main_dN_r07_pre"]) for r in ev_rows])
    post_all = np.array([float(r["main_dN_r07_post"]) for r in ev_rows])
    lim_max = max(float(np.max(pre_all)), float(np.max(post_all))) * 1.12
    ax_b.plot([0, lim_max], [0, lim_max], color="#64748B", lw=1.1, ls="--", label="Identity ($D_{\\mathrm{post}}=D_{\\mathrm{pre}}$)")

    for knd, (mk, col, lbl) in kind_styles.items():
        sub = [r for r in ev_rows if r["kind"] == knd]
        x = [float(r["main_dN_r07_pre"]) for r in sub]
        y = [float(r["main_dN_r07_post"]) for r in sub]
        ax_b.scatter(x, y, marker=mk, s=48, color=col, edgecolor="#0F172A", lw=0.6, alpha=0.88, label=f"{lbl} (n={len(sub)})", zorder=4)

    # Highlight pre-specified first valid event (event_01)
    ev1 = next(r for r in ev_rows if int(r["event_id"]) == 1)
    ax_b.annotate(
        "Event 01\n(snapshot)",
        (float(ev1["main_dN_r07_pre"]), float(ev1["main_dN_r07_post"])),
        xytext=(24, -22), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#1E3A8A",
        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=0.8),
    )

    sm = sum_map["main_dN_r07"]
    ax_b.text(
        0.03, 0.96,
        f"Mean $\\Delta D$ = {float(sm['diff_mean']):+.4f} "
        f"[{float(sm['diff_boot_ci95_lo']):+.4f}, {float(sm['diff_boot_ci95_hi']):+.4f}]\n"
        f"Median $\\Delta D$ = {float(sm['diff_median']):+.4f} | "
        f"Increased: {sm['n_increased']}/{sm['n_events']} ({float(sm['pct_increased']):.1f}%)\n"
        f"Wilcoxon p = {float(sm['wilcoxon_p']):.2e} | Sign p = {float(sm['sign_test_p']):.2e}",
        transform=ax_b.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1", alpha=0.94),
    )
    ax_b.set_xlim(0, lim_max)
    ax_b.set_ylim(0, lim_max)
    ax_b.set_xlabel("Pre-Impact Mean Density $D_{\\mathrm{pre}}$ ([-10, -5] min)")
    ax_b.set_ylabel("Early-Post Mean Density $D_{\\mathrm{post}}$ ([+3, +8] min)")
    ax_b.set_title("(b) Event-Level Paired Comparison ($\\Delta N$, $r \\geq 0.7$)", fontweight="bold", loc="left", fontsize=9.8)
    ax_b.grid(True, color="#E2E8F0", lw=0.5, ls=":")
    ax_b.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel (c): Forest plot of paired Delta D across main, thresholds, CM, drop-max, components, sectors, surrogate
    ax_c = fig.add_subplot(gs[1, :])
    forest_items = [
        ("main_dN_r07", "Main $\\Delta N$ ($r \\geq 0.7$)", "#1D4ED8"),
        ("dN_r06", "Threshold $\\Delta N$ ($r \\geq 0.6$)", "#2563EB"),
        ("dN_r08", "Threshold $\\Delta N$ ($r \\geq 0.8$)", "#3B82F6"),
        ("cm_removed_r07", "Common-Mode Removed ($r \\geq 0.7$)", "#D97706"),
        ("drop_max_min_r07_j16", "Drop-Max-Minute ($r \\geq 0.7$, $n\\geq 16$)", "#059669"),
        ("nez_vec_r07", "3-Component NEZ Vector ($r \\geq 0.7$)", "#7C3AED"),
        ("dE_r07", "Component $\\Delta E$ ($r \\geq 0.7$)", "#0891B2"),
        ("dZ_r07", "Component $\\Delta Z$ ($r \\geq 0.7$)", "#0E7490"),
        ("lat_auroral_lt70_r07", "Auroral Oval Pairs (MLAT $< 70^\\circ$)", "#B45309"),
        ("lat_polar_ge70_r07", "Polar Cap Pairs (MLAT $\\geq 70^\\circ$)", "#92400E"),
        ("sec_dayside_r07", "Dayside Pairs (06–18 MLT)", "#4338CA"),
        ("sec_nightside_r07", "Nightside Pairs (18–06 MLT)", "#312E81"),
        ("surr_circ_r07", "Circular-Shift Surrogate Null ($r \\geq 0.7$)", "#475569"),
    ]

    y_pos = np.arange(len(forest_items))[::-1]
    ax_c.axvline(0.0, color="#DC2626", lw=1.0, ls="--", zorder=1)
    for y_i, (key, label, col) in zip(y_pos, forest_items):
        r = sum_map[key]
        mean_v = float(r["diff_mean"])
        lo_v = float(r["diff_boot_ci95_lo"])
        hi_v = float(r["diff_boot_ci95_hi"])
        med_v = float(r["diff_median"])
        ax_c.errorbar(
            mean_v, y_i, xerr=[[mean_v - lo_v], [hi_v - mean_v]],
            fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6, zorder=4,
        )
        ax_c.scatter([med_v], [y_i], marker="D", s=26, facecolor="white", edgecolor=col, lw=1.1, zorder=5)
        ax_c.text(
            hi_v + 0.004, y_i,
            f"{mean_v:+.4f} [{lo_v:+.4f}, {hi_v:+.4f}] | med {med_v:+.4f} | inc {r['n_increased']}/{r['n_events']}",
            va="center", ha="left", fontsize=7.5, color="#1E293B", family="DejaVu Sans Mono",
        )

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([x[1] for x in forest_items], fontsize=8.3)
    x_max_ci = max(float(sum_map[k]["diff_boot_ci95_hi"]) for k, _, _ in forest_items)
    x_min_ci = min(float(sum_map[k]["diff_boot_ci95_lo"]) for k, _, _ in forest_items)
    ax_c.set_xlim(min(-0.02, x_min_ci - 0.015), x_max_ci + 0.145)
    ax_c.set_xlabel("Paired Early-Post minus Pre Network Density Change $\\Delta D = D_{[+3,+8]} - D_{[-10,-5]}$ (Circles: Mean ± 95% Event Bootstrap CI; Diamonds: Median)")
    ax_c.set_title("(c) Sensitivity, Common-Mode, Peak-Minute, Component, Sector, and Circular-Shift Controls (N = 36 Valid Events)", fontweight="bold", loc="left", fontsize=9.8)
    ax_c.grid(axis="x", color="#E2E8F0", lw=0.6, ls=":")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "pulse_synchrony_summary.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "pulse_synchrony_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_polar_snapshot_event01() -> None:
    snap = json.loads((PULSE_DIR / "pulse_snapshot_event01.json").read_text(encoding="utf-8"))
    stations = snap["stations"]
    M = len(stations)

    # Exact MLT -> polar angle mapping: MLT 0 at South (bottom), 6 at East (right), 12 at North (top), 18 at West (left)
    # Using ax.set_theta_zero_location('S') and ax.set_theta_direction(1) (CCW):
    # theta_rad = MLT * (2*pi / 24) => 0h=0(South), 6h=pi/2(East), 12h=pi(North), 18h=3pi/2(West)
    mlts = np.array([s["mlt_t0"] for s in stations], dtype=np.float64)
    mlats = np.array([s["mlat"] for s in stations], dtype=np.float64)
    thetas = mlts * (2.0 * math.pi / 24.0)
    colats = 90.0 - mlats  # radial coordinate: 0 at magnetic pole (90 deg), 35 at 55 deg MLAT

    pre = snap["pre_snapshot"]
    post = snap["post_snapshot"]

    # Compute node degrees in both panels on shared color scale
    def node_degrees(edges: list) -> np.ndarray:
        deg = np.zeros(M, dtype=np.int32)
        for u, v, _ in edges:
            deg[u] += 1
            deg[v] += 1
        return deg

    deg_pre = node_degrees(pre["edges"])
    deg_post = node_degrees(post["edges"])
    max_deg = max(int(np.max(deg_pre)), int(np.max(deg_post)), 1)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(11.6, 5.7), subplot_kw={"projection": "polar"}, constrained_layout=True
    )

    cmap = plt.get_cmap("YlGnBu")
    sc_ref = None

    for ax, panel_title, sdata, degs in [
        (axes[0], f"Pre-Impact Snapshot ($\\tau = {pre['tau_min']}$ min, {pre['utc']} UTC)", pre, deg_pre),
        (axes[1], f"Early Post-Impact Snapshot ($\\tau = +{post['tau_min']}$ min, {post['utc']} UTC)", post, deg_post),
    ]:
        ax.set_theta_zero_location("S")
        ax.set_theta_direction(1)  # Counter-clockwise: 0=Bottom, 6=Right, 12=Top, 18=Left
        ax.set_rlim(0, 35)  # 90 deg MLAT at center -> 55 deg MLAT at outer edge

        # Subtle nightside shading (MLT 18..24 and 0..6 -> theta in [3pi/2, 2pi] and [0, pi/2])
        th_night1 = np.linspace(0.0, 0.5 * math.pi, 60)
        th_night2 = np.linspace(1.5 * math.pi, 2.0 * math.pi, 60)
        ax.fill_between(th_night1, 0, 35, color="#E2E8F0", alpha=0.45, zorder=0)
        ax.fill_between(th_night2, 0, 35, color="#E2E8F0", alpha=0.45, zorder=0)

        ax.set_rticks([10, 20, 30])
        ax.set_yticklabels(["80°", "70°", "60°"], fontsize=7.5, color="#475569")
        ax.set_rlabel_position(30)
        ax.set_xticks([0, 0.5 * math.pi, math.pi, 1.5 * math.pi])
        ax.set_xticklabels(["00 MLT\n(Midnight)", "06 MLT\n(Dawn)", "12 MLT\n(Noon)", "18 MLT\n(Dusk)"], fontsize=8.3, fontweight="bold")
        ax.grid(True, color="#CBD5E1", lw=0.65, ls=":")

        # Draw ALL edges (no subsampling) as straight Cartesian chords across the polar disc
        edges_sorted = sorted(sdata["edges"], key=lambda e: e[2])
        n_e = len(edges_sorted)
        base_alpha = 0.28 if n_e <= 300 else 0.18
        xs = colats * np.sin(thetas)
        ys = -colats * np.cos(thetas)
        s_grid = np.linspace(0.0, 1.0, 24)
        for u, v, r_val in edges_sorted:
            xc = xs[u] + s_grid * (xs[v] - xs[u])
            yc = ys[u] + s_grid * (ys[v] - ys[u])
            rc = np.hypot(xc, yc)
            tc = np.mod(np.arctan2(xc, -yc), 2.0 * math.pi)
            ax.plot(
                tc, rc,
                color="#1E40AF", lw=0.65 + 0.8 * max(0.0, (r_val - 0.7) / 0.3),
                alpha=min(0.55, base_alpha + 0.25 * max(0.0, (r_val - 0.7) / 0.3)),
                zorder=2,
            )

        # Draw nodes sized & colored by degree
        sizes = 28 + 3.2 * degs
        sc = ax.scatter(
            thetas, colats, c=degs, cmap=cmap, vmin=0, vmax=max_deg,
            s=sizes, edgecolor="#0F172A", linewidths=0.65, zorder=4,
        )
        sc_ref = sc

        ax.set_title(
            f"{panel_title}\n"
            f"Window [{sdata['window_rel_min'][0]:+d}, {sdata['window_rel_min'][1]:+d}] min | "
            f"Edges = {sdata['n_edges_r07']}/{sdata['n_valid_pairs']} | "
            f"Density $D = {sdata['density_r07']:.3f}$",
            fontsize=9.2, fontweight="bold", pad=16,
        )

    cbar = fig.colorbar(sc_ref, ax=axes, orientation="horizontal", fraction=0.048, pad=0.07, aspect=42)
    cbar.set_label("Station Synchronous Degree $k_i$ (Number of Pairs with $r(\\Delta N) \\geq 0.7$)")

    fig.suptitle(
        f"Pre-Specified Event 01 ({snap['date']} {snap['utc_catalog']} UTC, {snap['kind']}, "
        f"$B_z = +{snap['Bz_cat_nT']:.1f}$ nT, $\\Delta P/P = {snap['dP_over_P']:.1f}$) — "
        f"Identical {M} SuperMAG Stations, $r \\geq {snap['threshold_r']}$, All Edges Drawn (No Subsampling)",
        fontsize=10.0, fontweight="bold",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "pulse_network_snapshot_event01.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "pulse_network_snapshot_event01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_summary_multipanel()
    plot_polar_snapshot_event01()
    print(f"Generated pulse figures in {FIG_DIR}:")
    for p in sorted(FIG_DIR.glob("*")):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
