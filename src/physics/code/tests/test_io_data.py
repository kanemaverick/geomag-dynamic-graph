"""Unit tests for io_data: strict npz validation, H magnitude, no-drop differencing, and CMR."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from geomag_physics.io_data import (
    apply_common_mode_removal,
    compute_horizontal_H,
    compute_hourly_diff,
    load_hourly_npz,
)


def _write_valid_npz(path: Path, n_t: int = 48, n_s: int = 6) -> None:
    time = np.arange(
        np.datetime64("2023-01-01T00", "h"),
        np.datetime64("2023-01-01T00", "h") + np.timedelta64(n_t, "h"),
        np.timedelta64(1, "h"),
    )
    rng = np.random.default_rng(42)
    np.savez(
        path,
        time=time,
        codes=np.array([f"ST{i:02d}" for i in range(n_s)], dtype="<U4"),
        lat=np.linspace(-65.0, 65.0, n_s),
        lon=np.linspace(-120.0, 120.0, n_s),
        mlat=np.linspace(-70.0, 70.0, n_s),
        mlon=np.linspace(0.0, 300.0, n_s),
        B=rng.normal(20000.0, 50.0, size=(n_t, n_s, 3)),
        dst=rng.normal(-10.0, 5.0, size=(n_t,)),
        bz=rng.normal(0.0, 3.0, size=(n_t,)),
        speed=rng.normal(400.0, 30.0, size=(n_t,)),
        density=rng.normal(5.0, 1.0, size=(n_t,)),
        pressure=rng.normal(2.0, 0.5, size=(n_t,)),
        mlat_algorithm=np.array("centered_dipole"),
    )


def test_load_hourly_npz_valid(tmp_path: Path) -> None:
    p = tmp_path / "hourly.npz"
    _write_valid_npz(p)
    ds = load_hourly_npz(p)
    assert ds.n_times == 48
    assert ds.n_stations == 6
    assert ds.metadata["npz_mlat_algorithm"] == "centered_dipole"
    assert len(ds.metadata["sha256"]) == 64


def test_load_hourly_npz_rejects_discontinuous_time(tmp_path: Path) -> None:
    p = tmp_path / "bad_time.npz"
    time = np.array(
        ["2023-01-01T00", "2023-01-01T01", "2023-01-01T03"], dtype="datetime64[h]"
    )
    np.savez(
        p,
        time=time,
        codes=np.array(["A", "B"]),
        lat=np.zeros(2),
        lon=np.zeros(2),
        mlat=np.zeros(2),
        mlon=np.zeros(2),
        B=np.zeros((3, 2, 3)),
        dst=np.zeros(3),
        bz=np.zeros(3),
        speed=np.zeros(3),
        density=np.zeros(3),
        pressure=np.zeros(3),
    )
    with pytest.raises(ValueError, match="strictly continuous"):
        load_hourly_npz(p)


def test_horizontal_H_and_no_drop_before_diff() -> None:
    # 5 hours, 2 stations; station 0 has NaN at hour 2
    B = np.zeros((5, 2, 3), dtype=np.float64)
    B[:, 0, 0] = [3.0, 6.0, np.nan, 12.0, 15.0]
    B[:, 0, 1] = [4.0, 8.0, 10.0, 16.0, 20.0]
    B[:, 1, 0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    B[:, 1, 1] = [10.0, 12.0, 15.0, 19.0, 24.0]

    H = compute_horizontal_H(B)
    assert np.allclose(H[[0, 1, 3, 4], 0], [5.0, 10.0, 20.0, 25.0])
    assert np.isnan(H[2, 0])  # missing X must yield NaN H

    dH = compute_hourly_diff(H)
    assert np.isnan(dH[0, 0]) and np.isnan(dH[0, 1])
    assert dH[1, 0] == pytest.approx(5.0)
    # Missing H[2,0] must make BOTH dH[2,0] and dH[3,0] NaN (never bridge across missing!)
    assert np.isnan(dH[2, 0])
    assert np.isnan(dH[3, 0])
    assert dH[4, 0] == pytest.approx(5.0)
    assert np.allclose(dH[1:, 1], [2.0, 3.0, 4.0, 5.0])


def test_common_mode_removal_causal_and_exact() -> None:
    rng = np.random.default_rng(7)
    n_t, n_s = 20, 10
    mlat = np.linspace(-70.0, 70.0, n_s)
    common = rng.normal(0.0, 50.0, size=(n_t, 1))
    local = rng.normal(0.0, 2.0, size=(n_t, n_s))
    dH = common + local
    dH[5, 0] = np.nan

    cmr_mean = apply_common_mode_removal(dH, mode="mean")
    assert np.isnan(cmr_mean[5, 0])
    # Each row's valid entries must have zero mean
    for t in range(n_t):
        valid = np.isfinite(cmr_mean[t])
        assert np.mean(cmr_mean[t, valid]) == pytest.approx(0.0, abs=1e-12)

    # Pure cos(mlat) ring-current signal must be removed exactly by mode="coslat"
    ring = common * np.cos(np.deg2rad(mlat))[None, :]
    cmr_cos = apply_common_mode_removal(ring, mlat=mlat, mode="coslat")
    assert np.allclose(cmr_cos, 0.0, atol=1e-10)
