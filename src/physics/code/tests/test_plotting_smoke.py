"""End-to-end smoke test of pipeline and PDF/PNG plotting in an isolated tmp_path fixture.

Strictly writes ONLY into pytest's temporary directory (never study/physics/results or evidence/).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from geomag_physics.pipeline import run_pipeline


def _build_minimal_test_npz(path: Path) -> None:
    """Create a tiny in-memory-like npz covering late 2021 + 2023 + May 2024 window for smoke test."""
    # Continuous 2021-12-20 .. 2024-05-16 is ~21,000h; keep test super fast by using
    # a 30-day continuous 2024-04-20..2024-05-20 fixture (720 hours) with 8 stations!
    n_t = 24 * 30
    n_s = 8
    time = np.arange(
        np.datetime64("2024-04-20T00", "h"),
        np.datetime64("2024-04-20T00", "h") + np.timedelta64(n_t, "h"),
        np.timedelta64(1, "h"),
    )
    rng = np.random.default_rng(20240510)
    mlat = np.array([72.0, 66.0, -64.0, 48.0, 30.0, 18.0, -22.0, -10.0])
    mlon = np.linspace(10.0, 330.0, n_s)
    lat = mlat * 0.95
    lon = np.linspace(-140.0, 140.0, n_s)

    # Smooth baseline + injected May 10 storm around index 497 (2024-05-10T17)
    dst = rng.normal(-6.0, 3.0, size=n_t)
    bz = rng.normal(1.0, 2.0, size=n_t)
    speed = rng.normal(380.0, 25.0, size=n_t)
    density = rng.normal(5.0, 1.0, size=n_t)
    pressure = rng.normal(2.0, 0.4, size=n_t)

    # Event 1 at idx=120 (2024-04-25T00), Event 2 at idx=497 (2024-05-10T17)
    for t0, peak in ((120, -85.0), (497, -380.0)):
        dst[t0 - 3 : t0] = [-18.0, -32.0, -44.0]
        dst[t0 : t0 + 10] = np.linspace(peak * 0.4, peak, 10)
        dst[t0 + 10 : t0 + 24] = np.linspace(peak * 0.9, -45.0, 14)
        bz[t0 - 4 : t0 + 8] = -25.0
        speed[t0 - 2 : t0 + 12] = 750.0
        pressure[t0 - 2 : t0 + 4] = 15.0

    # Station fields with common signal proportional to dst + local noise
    B = np.zeros((n_t, n_s, 3), dtype=np.float64)
    for s in range(n_s):
        H_series = 25000.0 + 0.8 * dst + rng.normal(0.0, 5.0, size=n_t)
        B[:, s, 0] = H_series * 0.98
        B[:, s, 1] = H_series * 0.20 + rng.normal(0.0, 2.0, size=n_t)
        B[:, s, 2] = 35000.0 + rng.normal(0.0, 5.0, size=n_t)

    np.savez(
        path,
        time=time,
        codes=np.array([f"OBS{i}" for i in range(n_s)], dtype="<U4"),
        lat=lat,
        lon=lon,
        mlat=mlat,
        mlon=mlon,
        B=B,
        dst=dst,
        bz=bz,
        speed=speed,
        density=density,
        pressure=pressure,
    )


def test_end_to_end_pipeline_and_figures(tmp_path: Path) -> None:
    npz_path = tmp_path / "tiny_hourly.npz"
    out_dir = tmp_path / "results"
    ev_dir = tmp_path / "evidence"
    _build_minimal_test_npz(npz_path)

    manifest = run_pipeline(
        data_path=npz_path,
        out_dir=out_dir,
        evidence_dir=ev_dir,
        topology_start="2024-04-20T00",
        test_start="2024-04-20T00",
        test_end="2024-05-19T23",
        n_boot=200,
        n_perm=200,
        seed=42,
    )

    assert manifest["event_counts_2023_2024"]["dst50_all"] == 2
    assert manifest["event_counts_2023_2024"]["dst100_all"] == 1
    assert (out_dir / "hourly_topology_2020_2024.csv.gz").exists()
    assert (out_dir / "events_dst50.csv").exists()
    assert (out_dir / "controls_dst50_nonoverlap.csv").exists()
    assert (out_dir / "controls_at_risk_dst50_nonoverlap.csv").exists()
    assert (out_dir / "summary_statistics.csv").exists()
    assert (out_dir / "confounder_regressions.csv").exists()
    assert (out_dir / "directed_lag_diagnostics.csv").exists()
    assert (out_dir / "may2024_hourly.csv").exists()

    # Every publication figure must produce both vector PDF and 300 DPI PNG
    for stem in (
        "fig1_network_snapshots",
        "fig2_superposed_epoch",
        "fig3_confounders_and_sensitivity",
        "fig4_may2024_case_study",
    ):
        pdf_p = out_dir / "figures" / f"{stem}.pdf"
        png_p = out_dir / "figures" / f"{stem}.png"
        assert pdf_p.exists() and pdf_p.stat().st_size > 1000
        assert png_p.exists() and png_p.stat().st_size > 1000
        # Also mirrored to evidence directory
        assert (ev_dir / "figures" / f"{stem}.pdf").exists()
        assert (ev_dir / "figures" / f"{stem}.png").exists()
