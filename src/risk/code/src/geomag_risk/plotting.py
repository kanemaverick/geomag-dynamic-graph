"""Publication-grade scientific figures (vector PDF + 300 DPI PNG) for exploratory risk evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import precision_recall_step_curve, roc_curve_np

TIER_COLORS = {
    "A": "#1f77b4",  # blue: Dst + Solar Wind
    "B": "#e67e22",  # orange: + Active stations, Amplitude, Common-mode EVR
    "C": "#2ca02c",  # green: + Macroscopic Network Topology
}

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return {"pdf": f"figures/{stem}.pdf", "png": f"figures/{stem}.png"}


def plot_fig1_pr_roc_calibration(
    test_el_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    fig_dir: Path,
) -> dict[str, str]:
    """Fig 1: Test (2023-2024) Step PR curve, ROC curve, and Calibration reliability curve."""
    y = test_el_df["y_3h_cross50"].to_numpy(dtype=np.int64)
    base_rate = float(np.mean(y))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # (a) Step Precision-Recall curve
    ax = axes[0]
    ax.axhline(base_rate, color="#666666", ls="--", lw=1.0, label=f"Base rate ({base_rate:.4f})")
    for tier, ls in (("A", "-"), ("B", "--"), ("C", "-.")):
        p = test_el_df[f"p_logreg_{tier}"].to_numpy(dtype=np.float64)
        prec, rec, _ = precision_recall_step_curve(y, p)
        row = metrics_df[(metrics_df["split"] == "test") & (metrics_df["model_id"] == f"logreg_{tier}")].iloc[0]
        ax.step(
            rec,
            prec,
            where="post",
            color=TIER_COLORS[tier],
            ls=ls,
            lw=1.7,
            label=f"LogReg {tier} (AP={row['ap']:.4f})",
        )
    # Annotate GBT AP in text box
    gbt_lines = []
    for tier in ("A", "B", "C"):
        row = metrics_df[(metrics_df["split"] == "test") & (metrics_df["model_id"] == f"gbt_{tier}")].iloc[0]
        gbt_lines.append(f"GBT {tier}: AP={row['ap']:.4f}")
    ax.text(
        0.97,
        0.62,
        "Aux Shallow GBT:\n" + "\n".join(gbt_lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall (Positive 3h Windows)")
    ax.set_ylabel("Precision")
    ax.set_title("(a) Precision-Recall (Step, Non-Trapezoidal)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # (b) ROC curve
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="#888888", ls=":", lw=1.0, label="Chance (0.500)")
    for tier, ls in (("A", "-"), ("B", "--"), ("C", "-.")):
        p = test_el_df[f"p_logreg_{tier}"].to_numpy(dtype=np.float64)
        fpr, tpr = roc_curve_np(y, p)
        row = metrics_df[(metrics_df["split"] == "test") & (metrics_df["model_id"] == f"logreg_{tier}")].iloc[0]
        ax.plot(
            fpr,
            tpr,
            color=TIER_COLORS[tier],
            ls=ls,
            lw=1.7,
            label=f"LogReg {tier} (AUC={row['roc_auc']:.4f})",
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("(b) ROC Curve (Test 2023-2024)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # (c) Calibration reliability curve
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#888888", ls=":", lw=1.0, label="Ideal calibration")
    for tier, marker in (("A", "o"), ("B", "s"), ("C", "^")):
        sub = calib_df[(calib_df["split"] == "test") & (calib_df["model_id"] == f"logreg_{tier}")].copy()
        sub = sub[sub["n_hours"] >= 5]
        row = metrics_df[(metrics_df["split"] == "test") & (metrics_df["model_id"] == f"logreg_{tier}")].iloc[0]
        ax.plot(
            sub["mean_pred_prob"],
            sub["obs_freq"],
            marker=marker,
            ms=4.5,
            lw=1.4,
            color=TIER_COLORS[tier],
            label=f"LogReg {tier} (BS={row['brier']:.5f})",
        )
    ax.set_xlim(-0.02, 0.85)
    ax.set_ylim(-0.02, 0.85)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed 3h Crossing Frequency")
    ax.set_title("(c) Reliability / Calibration (Test 2023-2024)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.suptitle(
        "Exploratory 2023-2024 Replay (50 Events, 149 Pos / 15,093 Eligible Hours) — Not Prospective Real-Time Validation",
        y=1.03,
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save_dual(fig, fig_dir, "fig1_pr_roc_calibration")


def plot_fig2_marginal_deltas_bootstrap(
    boot_7d: pd.DataFrame,
    boot_14d: pd.DataFrame,
    fig_dir: Path,
) -> dict[str, str]:
    """Fig 2: Paired calendar-block bootstrap 95% CIs for C-B (primary) and B-A contrasts."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), sharey=True)
    combined = pd.concat([boot_7d, boot_14d], ignore_index=True)

    specs = [
        ("logreg", "C-B", 7, "LogReg C-B (7d primary)", "#2ca02c", "o"),
        ("logreg", "C-B", 14, "LogReg C-B (14d sens.)", "#2ca02c", "D"),
        ("logreg", "B-A", 7, "LogReg B-A (7d primary)", "#e67e22", "o"),
        ("logreg", "B-A", 14, "LogReg B-A (14d sens.)", "#e67e22", "D"),
        ("gbt", "C-B", 7, "GBT C-B (7d aux.)", "#1f77b4", "s"),
        ("gbt", "C-B", 14, "GBT C-B (14d aux.)", "#1f77b4", "^"),
        ("gbt", "B-A", 7, "GBT B-A (7d aux.)", "#7f7f7f", "s"),
        ("gbt", "B-A", 14, "GBT B-A (14d aux.)", "#7f7f7f", "^"),
    ]

    panels = [
        ("ap", "(a) Δ Average Precision (Higher = Better)"),
        ("brier", "(b) Δ Brier Score (Lower = Better)"),
        ("roc_auc", "(c) Δ ROC-AUC (Higher = Better)"),
    ]

    y_pos = np.arange(len(specs))[::-1]
    for ax, (metric, title) in zip(axes, panels):
        ax.axvline(0.0, color="#333333", ls="--", lw=1.0)
        for idx_s, (fam, con, bdays, label, color, marker) in enumerate(specs):
            sub = combined[
                (combined["family"] == fam)
                & (combined["contrast"] == con)
                & (combined["block_days"] == bdays)
                & (combined["metric"] == metric)
            ]
            if sub.empty:
                continue
            r = sub.iloc[0]
            pt = float(r["point_estimate"])
            lo = float(r["ci95_lo"])
            hi = float(r["ci95_hi"])
            yp = y_pos[idx_s]
            alpha = 1.0 if bdays == 7 else 0.72
            ax.errorbar(
                pt,
                yp,
                xerr=[[pt - lo], [hi - pt]],
                fmt=marker,
                color=color,
                ecolor=color,
                elinewidth=1.6 if bdays == 7 else 1.2,
                capsize=3.5,
                ms=5.5,
                alpha=alpha,
            )
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25, lw=0.6)
        ax.axhline(3.5, color="#cccccc", ls="-", lw=0.8)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([s[3] for s in specs])
    fig.suptitle(
        "Marginal Contribution Contrasts (Paired Calendar-Time Block Bootstrap 95% CI, B=2,000, Test 2023-2024)",
        y=1.02,
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save_dual(fig, fig_dir, "fig2_marginal_deltas_bootstrap")


def plot_fig3_event_alerts_and_leadtime(
    alert_summary_df: pd.DataFrame,
    fig_dir: Path,
) -> dict[str, str]:
    """Fig 3: Frozen 2022 P99 threshold operational alert counts and lead-time distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # (a) Test 2023-2024 Hits, Misses, False Alarms
    ax = axes[0]
    order = ["logreg_A", "logreg_B", "logreg_C", "gbt_A", "gbt_B", "gbt_C"]
    sub = alert_summary_df[(alert_summary_df["split"] == "test")].set_index("model_id").loc[order]
    x = np.arange(len(order))
    w = 0.25
    b_hits = ax.bar(x - w, sub["n_hits"], width=w, color="#2ca02c", label="Hits (1-to-1)")
    b_miss = ax.bar(x, sub["n_misses"], width=w, color="#d62728", label="Misses")
    b_fa = ax.bar(x + w, sub["n_false_alarms"], width=w, color="#ff7f0e", label="False Alarms")
    for bars in (b_hits, b_miss, b_fa):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{int(h)}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{m}\n(POD={sub.loc[m, 'pod_event_recall']:.2f}\nFAR={sub.loc[m, 'far_false_alarm_ratio']:.2f})" for m in order],
        fontsize=7.8,
    )
    ax.set_ylabel("Count (50 Evaluable Test Events)")
    ax.set_title("(a) Test 2023-2024 Alerts (Frozen Val-2022 P99, 3h Cooldown)")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(loc="upper right", frameon=True)

    # (b) Lead-time distribution for LogReg A, B, C (both relative to crossing start & end)
    ax = axes[1]
    lr_sub = sub.loc[["logreg_A", "logreg_B", "logreg_C"]]
    cats = [
        ("lead_to_start_0h_count", "0h to Start\n(1h to End)"),
        ("lead_to_start_1h_count", "1h to Start\n(2h to End)"),
        ("lead_to_start_2h_count", "2h to Start\n(3h to End)"),
    ]
    cx = np.arange(len(cats))
    bw = 0.24
    for idx_t, tier in enumerate(("A", "B", "C")):
        vals = [int(lr_sub.loc[f"logreg_{tier}", c[0]]) for c in cats]
        bars = ax.bar(
            cx + (idx_t - 1) * bw,
            vals,
            width=bw,
            color=TIER_COLORS[tier],
            label=f"LogReg {tier} (hits={int(lr_sub.loc[f'logreg_{tier}', 'n_hits'])})",
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.3, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(cx)
    ax.set_xticklabels([c[1] for c in cats])
    ax.set_ylabel("Number of Detected Events (Hits)")
    ax.set_title("(b) Lead Time of Test Hits (Relative to Crossing Start & End)")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Operational Alert Replay with Unlabeled Val-2022 P99 Threshold & 3h Cooldown (1-to-1 Matching)",
        y=1.02,
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save_dual(fig, fig_dir, "fig3_event_alerts_and_leadtime")


def plot_fig4_logreg_coefficients(
    coef_all_df: pd.DataFrame,
    feature_meta_df: pd.DataFrame,
    fig_dir: Path,
) -> dict[str, str]:
    """Fig 4: Standardized L2 Logistic Regression coefficients in Model C and Tier B/C comparison."""
    tier_map = dict(zip(feature_meta_df["name"], feature_meta_df["tier"]))
    c_cont = coef_all_df[
        (coef_all_df["model_id"] == "logreg_C") & (coef_all_df["column_kind"] == "continuous_zscore")
    ].copy()
    c_cont["tier_group"] = c_cont["input_column"].map(tier_map)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # (a) Top 18 continuous features by |coef| in Model C
    ax = axes[0]
    top = c_cont.sort_values("abs_coefficient", ascending=False).head(18).iloc[::-1]
    colors = [TIER_COLORS[t] for t in top["tier_group"]]
    y = np.arange(len(top))
    ax.barh(y, top["coefficient"], color=colors, height=0.7)
    ax.axvline(0.0, color="#333333", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(top["input_column"], fontsize=8.0)
    ax.set_xlabel("Standardized L2 LogReg Coefficient (Log-Odds per 1 SD)")
    ax.set_title("(a) Top 18 Standardized Coefficients in Model C")
    ax.grid(axis="x", alpha=0.25, lw=0.6)

    # Legend patches for tier colors
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=TIER_COLORS["A"], label="Tier A: Dst + Solar Wind"),
        Patch(facecolor=TIER_COLORS["B"], label="Tier B: Stations / Amp / CM-EVR"),
        Patch(facecolor=TIER_COLORS["C"], label="Tier C: Network Topology"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=8.0)

    # (b) All Tier B + Tier C continuous coefficients in Model B vs Model C
    ax = axes[1]
    bc_cols = list(feature_meta_df[feature_meta_df["tier"].isin(["B", "C"])]["name"])
    b_map = dict(
        zip(
            coef_all_df[coef_all_df["model_id"] == "logreg_B"]["input_column"],
            coef_all_df[coef_all_df["model_id"] == "logreg_B"]["coefficient"],
        )
    )
    c_map = dict(
        zip(
            coef_all_df[coef_all_df["model_id"] == "logreg_C"]["input_column"],
            coef_all_df[coef_all_df["model_id"] == "logreg_C"]["coefficient"],
        )
    )
    y2 = np.arange(len(bc_cols))[::-1]
    bh = 0.36
    vals_b = [b_map.get(col, 0.0) for col in bc_cols]
    vals_c = [c_map.get(col, 0.0) for col in bc_cols]
    ax.barh(y2 + bh / 2.0, vals_b, height=bh, color=TIER_COLORS["B"], alpha=0.85, label="Model B")
    ax.barh(y2 - bh / 2.0, vals_c, height=bh, color=TIER_COLORS["C"], alpha=0.85, label="Model C")
    ax.axvline(0.0, color="#333333", lw=0.9)
    ax.axhline(len(bc_cols) - 4.5, color="#888888", ls="--", lw=0.8)
    ax.set_yticks(y2)
    ax.set_yticklabels(bc_cols, fontsize=8.0)
    ax.set_xlabel("Standardized L2 LogReg Coefficient (Log-Odds per 1 SD)")
    ax.set_title("(b) Tier B & Tier C Standardized Weights (Model B vs Model C)")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.suptitle(
        "Frozen L2 Logistic Regression (C=1.0, Unweighted, Fitted on Train 2012-2021 Only)",
        y=1.01,
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save_dual(fig, fig_dir, "fig4_logreg_coefficients")
