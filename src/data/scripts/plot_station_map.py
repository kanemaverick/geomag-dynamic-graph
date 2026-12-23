#!/usr/bin/env python3
"""Generate publication-quality vector PDF and 300 dpi PNG figures for the
global geomagnetic observatory network and multi-year data coverage audit.

Outputs (saved in study/data/figures/):
  - world_station_map.pdf & world_station_map.png (300 dpi)
  - coverage_audit_summary.pdf & coverage_audit_summary.png (300 dpi)
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = DATA_DIR / "figures"
SCRIPTS_DIR = DATA_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from select_stations import dipole_pole_deg, geo_to_centered_dipole_rotation  # noqa: E402

# Excluded Kyoto Dst stations for visual reference (WGS84 approx from WDC metadata)
EXCLUDED_DST_COORDS = {
    "HER": (-34.425, 19.225),
    "HON": (21.320, -158.000),
    "KAK": (36.232, 140.186),
    "SJG": (18.111, -66.150),
}


def load_land_polygons(geojson_path: Path) -> list[Polygon]:
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    polys: list[Polygon] = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        if gtype == "Polygon":
            if coords:
                polys.append(Polygon(np.asarray(coords[0])[:, :2], closed=True))
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly:
                    polys.append(Polygon(np.asarray(poly[0])[:, :2], closed=True))
    return polys


def dipole_latitude_curve(mlat_deg: float, n_pts: int = 720) -> tuple[np.ndarray, np.ndarray]:
    """Compute geographic (lon, lat) curve of constant Centered Dipole latitude."""
    lat_p, lon_p = dipole_pole_deg()
    rot = geo_to_centered_dipole_rotation(lat_p, lon_p)  # GEO -> MAG
    inv_rot = rot.T  # MAG -> GEO

    mlons = np.linspace(-180.0, 180.0, n_pts)
    mlat_r = math.radians(mlat_deg)
    mlon_r = np.deg2rad(mlons)
    r_mag = np.stack(
        [
            np.full_like(mlon_r, math.cos(mlat_r)) * np.cos(mlon_r),
            np.full_like(mlon_r, math.cos(mlat_r)) * np.sin(mlon_r),
            np.full_like(mlon_r, math.sin(mlat_r)),
        ],
        axis=-1,
    )
    r_geo = r_mag @ inv_rot.T
    lats = np.rad2deg(np.arcsin(np.clip(r_geo[:, 2], -1.0, 1.0)))
    lons = np.rad2deg(np.arctan2(r_geo[:, 1], r_geo[:, 0]))
    order = np.argsort(lons)
    return lons[order], lats[order]


def plot_world_station_map(
    summary_rows: list[dict],
    agg: dict,
    out_stem: str = "world_station_map",
    title_suffix: str = "",
) -> None:
    land_path = DATA_DIR / "raw" / "ne_110m_land.geojson"
    polys = load_land_polygons(land_path)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(12.2, 6.0), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[4.3, 1.05], wspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[0, 1], sharey=ax)

    # Ocean background & land polygons
    ax.set_facecolor("#F6F9FC")
    pc = PatchCollection(polys, facecolor="#E5E9F0", edgecolor="#8F9AA8", linewidths=0.45, zorder=1)
    ax.add_collection(pc)

    # Graticule
    for lon_g in range(-180, 181, 60):
        ax.axvline(lon_g, color="#CBD5E1", lw=0.5, ls=":", zorder=2)
    for lat_g in range(-60, 61, 30):
        ax.axhline(lat_g, color="#CBD5E1", lw=0.5, ls=":", zorder=2)
    ax.axhline(0, color="#94A3B8", lw=0.65, ls="--", zorder=2)

    # Centered dipole magnetic equator & +-60 deg auroral latitudes
    for mlat_val, style, lbl in [
        (0.0, {"color": "#D97706", "lw": 1.3, "ls": "--"}, "Dipole equator (mlat = 0°)"),
        (60.0, {"color": "#7C3AED", "lw": 1.0, "ls": "-."}, "Dipole ±60° (auroral zone)"),
        (-60.0, {"color": "#7C3AED", "lw": 1.0, "ls": "-."}, None),
    ]:
        clon, clat = dipole_latitude_curve(mlat_val)
        # Break lines across dateline jumps
        jumps = np.where(np.abs(np.diff(clon)) > 30.0)[0] + 1
        for seg_lon, seg_lat in zip(np.split(clon, jumps), np.split(clat, jumps)):
            ax.plot(seg_lon, seg_lat, label=lbl, zorder=3, **style)
            lbl = None

    lats = np.array([float(r["lat_deg"]) for r in summary_rows])
    lons = np.array([float(r["lon_deg"]) for r in summary_rows])
    mlats = np.array([float(r["mlat_deg"]) for r in summary_rows])
    cov_all = np.array([float(r["overall_cov_2012_2024"]) * 100.0 for r in summary_rows])
    is_im = np.array([str(r["intermagnet"]).lower() == "true" for r in summary_rows])

    vmin = max(50.0, math.floor(float(np.min(cov_all)) / 5.0) * 5.0)
    cmap = plt.get_cmap("viridis")

    # Plot INTERMAGNET (circles) and non-INTERMAGNET WDC (squares)
    sc_im = ax.scatter(
        lons[is_im], lats[is_im], c=cov_all[is_im], cmap=cmap, vmin=vmin, vmax=100.0,
        s=52, marker="o", edgecolors="#111827", linewidths=0.65, zorder=5,
        label=f"Selected WDC / INTERMAGNET (n={int(np.sum(is_im))})",
    )
    if np.any(~is_im):
        ax.scatter(
            lons[~is_im], lats[~is_im], c=cov_all[~is_im], cmap=cmap, vmin=vmin, vmax=100.0,
            s=52, marker="s", edgecolors="#111827", linewidths=0.65, zorder=5,
            label=f"Selected WDC non-INTERMAGNET (n={int(np.sum(~is_im))})",
        )

    # Plot excluded Dst stations
    ex_lons = [v[1] for v in EXCLUDED_DST_COORDS.values()]
    ex_lats = [v[0] for v in EXCLUDED_DST_COORDS.values()]
    ax.scatter(
        ex_lons, ex_lats, marker="X", s=78, facecolor="#DC2626", edgecolor="white",
        linewidths=0.8, zorder=6, label="Excluded Kyoto Dst stations (HER, HON, KAK, SJG)",
    )
    offsets = {"HER": (4, -6), "HON": (4, 4), "KAK": (4, -6), "SJG": (4, 4)}
    for code, (elat, elon) in EXCLUDED_DST_COORDS.items():
        dx, dy = offsets[code]
        ax.annotate(
            code, (elon, elat), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.5, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#FCA5A5", alpha=0.85, lw=0.5),
            zorder=7,
        )

    ax.set_xlim(-180, 180)
    ax.set_ylim(-85, 85)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_xticklabels(["180°W", "120°W", "60°W", "0°", "60°E", "120°E", "180°E"])
    ax.set_yticks(range(-60, 61, 30))
    ax.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"])
    ax.set_xlabel("Geographic Longitude")
    ax.set_ylabel("Geographic Latitude")

    ax.set_title(
        f"Global Geomagnetic Observatory Network (WDC Edinburgh, N = {len(summary_rows)}, 2012–2024){title_suffix}\n"
        f"Mean Valid Coverage — Train (2012–21): {agg['train_2012_2021']*100:.1f}% | "
        f"Val (2022): {agg['val_2022']*100:.1f}% | Test (2023–24): {agg['test_2023_2024']*100:.1f}%",
        fontsize=10.5, fontweight="bold", pad=8,
    )

    cbar = fig.colorbar(sc_im, ax=ax, orientation="horizontal", pad=0.17, fraction=0.048, aspect=42)
    cbar.set_label("2012–2024 Full-Vector (X, Y, Z) Hourly Coverage (%)")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.11),
        fontsize=7.6, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", ncol=3,
    )

    # Right marginal histogram: Geographic vs Centered-Dipole Latitude distribution
    bins = np.arange(-90, 91, 15)
    centers = 0.5 * (bins[:-1] + bins[1:])
    cnt_geo, _ = np.histogram(lats, bins=bins)
    cnt_mag, _ = np.histogram(mlats, bins=bins)
    ax_hist.barh(centers - 2.6, cnt_geo, height=5.0, color="#3B82F6", alpha=0.80, label="Geographic lat")
    ax_hist.barh(centers + 2.6, cnt_mag, height=5.0, color="#F59E0B", alpha=0.80, label="Dipole mlat")
    ax_hist.axhline(0, color="#94A3B8", lw=0.65, ls="--")
    ax_hist.set_xlabel("Station Count")
    ax_hist.set_title("Latitude\nDistribution", fontsize=9.5, fontweight="bold")
    ax_hist.grid(axis="x", color="#E2E8F0", lw=0.6, ls=":")
    ax_hist.tick_params(axis="y", labelleft=False)
    ax_hist.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{out_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_audit(summary_rows: list[dict], yearly_rows: list[dict], audit: dict, omni_audit: dict) -> None:
    years = [str(y) for y in range(2012, 2025)]
    mlat_by_code = {r["code"]: float(r["mlat_deg"]) for r in summary_rows}
    st_rows = [r for r in yearly_rows if r["code"] != "MEAN_ALL_68"]
    st_rows.sort(key=lambda r: -mlat_by_code[r["code"]])

    mat = np.array([[float(r[y]) * 100.0 for y in years] for r in st_rows], dtype=np.float64)
    codes_sorted = [f"{r['code']} ({mlat_by_code[r['code']]:+5.1f}°)" for r in st_rows]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 11.5), gridspec_kw={"width_ratios": [2.2, 1.2]}, constrained_layout=True
    )

    im = ax1.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=100.0, interpolation="nearest")
    ax1.set_xticks(range(len(years)))
    ax1.set_xticklabels(years, rotation=45, ha="right")
    ax1.set_yticks(range(len(codes_sorted)))
    ax1.set_yticklabels(codes_sorted, fontsize=6.6, family="DejaVu Sans Mono")
    ax1.axvline(9.5, color="#F97316", lw=1.6, ls="--")
    ax1.axvline(10.5, color="#EF4444", lw=1.6, ls="--")
    ax1.set_title("Per-Station Annual Vector (X,Y,Z) Coverage (%)\nSorted North→South by Dipole mlat | Split: Train | Val | Test", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, orientation="horizontal", pad=0.03, fraction=0.025)
    cbar.set_label("Valid Hourly Vector Coverage (%)")

    # Right panel: Annual mean coverage (WDC stations vs OMNI2 Dst & Bz)
    yr_ints = np.arange(2012, 2025)
    wdc_mean = [audit["aggregate_coverage"]["by_year"][str(y)]["mean_station_coverage"] * 100.0 for y in yr_ints]
    wdc_ge90 = [audit["aggregate_coverage"]["by_year"][str(y)]["stations_ge_90pct"] for y in yr_ints]
    omni_dst = [omni_audit["per_year"][str(y)]["dst"]["coverage"] * 100.0 for y in yr_ints]
    omni_bz = [omni_audit["per_year"][str(y)]["bz"]["coverage"] * 100.0 for y in yr_ints]
    omni_p = [omni_audit["per_year"][str(y)]["pressure"]["coverage"] * 100.0 for y in yr_ints]

    ax2.plot(yr_ints, wdc_mean, "o-", color="#2563EB", lw=2.0, label="WDC 68-station mean (%)")
    ax2.plot(yr_ints, omni_dst, "s--", color="#059669", lw=1.6, label="OMNI2 Dst (%)")
    ax2.plot(yr_ints, omni_bz, "^-.", color="#D97706", lw=1.5, label="OMNI2 Bz GSM (%)")
    ax2.plot(yr_ints, omni_p, "d:", color="#7C3AED", lw=1.5, label="OMNI2 Pressure (%)")
    ax2.axvspan(2021.5, 2022.5, color="#FEF3C7", alpha=0.55, label="Val (2022)")
    ax2.axvspan(2022.5, 2024.5, color="#FEE2E2", alpha=0.45, label="Test (2023–2024)")
    ax2.set_ylim(0, 105)
    ax2.set_xlim(2011.6, 2024.4)
    ax2.set_xticks(yr_ints)
    ax2.set_xticklabels([str(y) for y in yr_ints], rotation=45, ha="right")
    ax2.set_ylabel("Coverage (%)")
    ax2.set_xlabel("Year (UTC)")
    ax2.grid(True, color="#E2E8F0", lw=0.7)
    ax2.set_title("Annual Coverage Trajectory\n(WDC Ground Stations & NASA OMNI2)", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.94)

    for y_i, cov_v, n90 in zip(yr_ints, wdc_mean, wdc_ge90):
        if y_i <= 2020:
            offset = (0, -24 if (y_i % 2 == 0) else -16)
            ha = "center"
        elif y_i == 2021:
            offset = (-12, -18)
            ha = "right"
        elif y_i == 2022:
            offset = (-10, -14)
            ha = "right"
        elif y_i == 2023:
            offset = (-10, -14)
            ha = "right"
        else:
            offset = (-10, 4)
            ha = "right"
        ax2.annotate(f"{cov_v:.1f}%\n({n90})", (y_i, cov_v), xytext=offset,
                     textcoords="offset points", ha=ha, fontsize=6.5, color="#1E3A8A")

    fig.savefig(FIG_DIR / "coverage_audit_summary.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "coverage_audit_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with (DATA_DIR / "station_summary.csv").open("r", encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))
    with (DATA_DIR / "yearly_coverage.csv").open("r", encoding="utf-8") as f:
        yearly_rows = list(csv.DictReader(f))
    audit = json.loads((DATA_DIR / "wdc_audit.json").read_text(encoding="utf-8"))
    omni_audit = json.loads((DATA_DIR / "omni_audit.json").read_text(encoding="utf-8"))

    plot_world_station_map(summary_rows, audit["aggregate_coverage"], "world_station_map", "")
    plot_coverage_audit(summary_rows, yearly_rows, audit, omni_audit)

    # Also plot post-QC effective coverage map if hourly_qc_report.json exists
    qc_summary_path = DATA_DIR / "station_summary_qc.csv"
    qc_report_path = DATA_DIR / "hourly_qc_report.json"
    if qc_summary_path.exists() and qc_report_path.exists():
        with qc_summary_path.open("r", encoding="utf-8") as f:
            qc_rows = list(csv.DictReader(f))
        qc_rep = json.loads(qc_report_path.read_text(encoding="utf-8"))
        plot_world_station_map(
            qc_rows,
            qc_rep["summary"]["post_qc_coverage"],
            "world_station_map_qc",
            " [Post-QC Effective Coverage]",
        )
    print(f"Generated figures in {FIG_DIR}:")
    for p in sorted(FIG_DIR.glob("*")):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
