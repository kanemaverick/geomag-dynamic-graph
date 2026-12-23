"""Unit and contract tests for study/data geomagnetic & OMNI2 data pipeline."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

DATA_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = DATA_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from select_stations import (  # noqa: E402
    compute_mlt_from_mlon,
    dipole_pole_deg,
    geo_to_centered_dipole,
    geo_to_centered_dipole_rotation,
)
from build_hourly import (  # noqa: E402
    parse_float_or_sentinel,
    parse_timestamp_to_hour_index,
)

EXPECTED_START = np.datetime64("2012-01-01T00", "h")
EXPECTED_END = np.datetime64("2024-12-31T23", "h")
EXPECTED_T = 113976  # 13 years (2012, 2016, 2020, 2024 leap) = 4749 days * 24h
EXCLUDED_DST_STATIONS = {"HER", "HON", "KAK", "SJG"}


def test_centered_dipole_rotation_and_poles():
    lat_p, lon_p = dipole_pole_deg()
    assert 80.0 < lat_p < 81.5
    assert -74.0 < lon_p < -71.0

    rot = geo_to_centered_dipole_rotation(lat_p, lon_p)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-12)

    mlat_n, _ = geo_to_centered_dipole(lat_p, lon_p)
    assert math.isclose(float(mlat_n), 90.0, abs_tol=1e-6)

    anti_lon = lon_p + 180.0 if lon_p <= 0 else lon_p - 180.0
    mlat_s, _ = geo_to_centered_dipole(-lat_p, anti_lon)
    assert math.isclose(float(mlat_s), -90.0, abs_tol=1e-6)

    # Known station sanity checks: ESK (~57.5 mlat), HUA (~-1 mlat), THL (~87 mlat)
    mlat_esk, mlon_esk = geo_to_centered_dipole(55.314, -3.206)
    assert 55.0 < float(mlat_esk) < 60.0
    assert 75.0 < float(mlon_esk) < 90.0

    mlat_hua, _ = geo_to_centered_dipole(-12.05, -75.33)
    assert -5.0 < float(mlat_hua) < 2.0


def test_mlt_consistency():
    times = np.array(["2020-03-20T00", "2020-03-20T06", "2020-03-20T12", "2020-03-20T18"], dtype="datetime64[h]")
    mlons = np.array([0.0, 90.0, 180.0, -90.0])
    mlt = compute_mlt_from_mlon(times, mlons)
    assert mlt.shape == (4, 4)
    assert np.all((mlt >= 0.0) & (mlt < 24.0))
    # 90 deg east in mlon must always be +6 hours in MLT (mod 24)
    diff_90 = (mlt[:, 1] - mlt[:, 0]) % 24.0
    np.testing.assert_allclose(diff_90, 6.0, atol=1e-9)
    # 6 hours later in UTC should advance MLT by ~6 hours (within ~0.2h due to dipole tilt)
    dt_6h = (mlt[1, 0] - mlt[0, 0]) % 24.0
    assert 5.5 < dt_6h < 6.5


def test_sentinel_and_timestamp_parsers():
    for bad in ("", "99999.0", "999999.0", "88888.0", "-99999.0", "NaN", "85000.0"):
        v, is_bad = parse_float_or_sentinel(bad)
        assert is_bad and math.isnan(v)

    v, is_bad = parse_float_or_sentinel("17591.4")
    assert not is_bad and math.isclose(v, 17591.4)

    # Verify HDZF->XYZ conversion matches WDC ESK 2020-01-01 00:00:00
    h, d_deg = 17599.2, -1.704
    x = h * math.cos(math.radians(d_deg))
    y = h * math.sin(math.radians(d_deg))
    assert abs(x - 17591.4) < 0.15
    assert abs(y - (-523.4)) < 0.15

    start_unix_h = int(EXPECTED_START.astype("datetime64[s]").astype(np.int64)) // 3600
    stats = {"minute_00": 0, "minute_30_floored": 0, "other_minute": 0, "unparseable": 0, "out_of_range": 0}
    assert parse_timestamp_to_hour_index("2012-01-01 00:00:00", start_unix_h, EXPECTED_T, stats) == 0
    assert parse_timestamp_to_hour_index("2012-01-01 00:30:00", start_unix_h, EXPECTED_T, stats) == 0
    assert parse_timestamp_to_hour_index("2012-01-01 00:15:00", start_unix_h, EXPECTED_T, stats) is None
    assert stats["minute_00"] == 1
    assert stats["minute_30_floored"] == 1
    assert stats["other_minute"] == 1


@pytest.mark.skipif(not (DATA_DIR / "omni.npz").exists(), reason="omni.npz not built yet")
def test_omni_npz_contract():
    with np.load(DATA_DIR / "omni.npz", allow_pickle=False) as d:
        assert set(d.files) == {"time", "dst", "bz", "speed", "density", "pressure"}
        t = d["time"]
        assert t.dtype == np.dtype("datetime64[h]")
        assert len(t) == EXPECTED_T
        assert t[0] == EXPECTED_START and t[-1] == EXPECTED_END
        assert np.all(np.diff(t) == np.timedelta64(1, "h"))

        # Check no sentinel values leaked through
        assert np.nanmax(np.abs(d["bz"])) < 200.0
        assert np.nanmax(d["density"]) < 500.0
        assert np.nanmax(d["speed"]) < 3000.0
        assert np.nanmax(d["pressure"]) < 99.0
        assert np.nanmax(np.abs(d["dst"])) < 1000.0

        # Verify May 2024 Gannon storm extreme minimum Dst
        may24 = (t >= np.datetime64("2024-05-01T00", "h")) & (t < np.datetime64("2024-06-01T00", "h"))
        min_may24 = float(np.nanmin(d["dst"][may24]))
        assert -450.0 <= min_may24 <= -350.0


@pytest.mark.skipif(not (DATA_DIR / "hourly.npz").exists(), reason="hourly.npz not built yet")
def test_hourly_npz_shared_interface_contract():
    with np.load(DATA_DIR / "hourly.npz", allow_pickle=False) as d:
        required = {"time", "codes", "lat", "lon", "mlat", "mlon", "B", "dst", "bz", "speed", "density", "pressure"}
        assert required.issubset(set(d.files))

        t = d["time"]
        codes = d["codes"]
        n = len(codes)
        assert 50 <= n <= 80
        assert codes.dtype.kind == "U"
        assert len(set(codes.tolist())) == n
        assert len(set(c.upper() for c in codes.tolist()) & EXCLUDED_DST_STATIONS) == 0

        assert t.dtype == np.dtype("datetime64[h]")
        assert len(t) == EXPECTED_T
        assert t[0] == EXPECTED_START and t[-1] == EXPECTED_END
        assert np.all(np.diff(t) == np.timedelta64(1, "h"))

        for k in ("lat", "lon", "mlat", "mlon"):
            assert d[k].shape == (n,)
            assert np.issubdtype(d[k].dtype, np.floating)
            assert np.all(np.isfinite(d[k]))
        assert np.all((d["lat"] >= -90.0) & (d["lat"] <= 90.0))
        assert np.all((d["lon"] >= -180.0) & (d["lon"] <= 180.0))
        assert np.all((d["mlat"] >= -90.0) & (d["mlat"] <= 90.0))
        assert np.all((d["mlon"] >= -180.0) & (d["mlon"] <= 180.0))

        b = d["B"]
        assert b.shape == (EXPECTED_T, n, 3)
        assert np.issubdtype(b.dtype, np.floating)
        finite_b = b[np.isfinite(b)]
        assert len(finite_b) > 0
        assert float(np.max(np.abs(finite_b))) < 80000.0

        for k in ("dst", "bz", "speed", "density", "pressure"):
            assert d[k].shape == (EXPECTED_T,)
            assert np.issubdtype(d[k].dtype, np.floating)


@pytest.mark.skipif(not (DATA_DIR / "hourly_qc.npz").exists(), reason="hourly_qc.npz not built yet")
def test_hourly_qc_npz_contract():
    with np.load(DATA_DIR / "hourly.npz", allow_pickle=False) as d0, np.load(
        DATA_DIR / "hourly_qc.npz", allow_pickle=False
    ) as d1:
        assert d0.files == d1.files
        for k in d0.files:
            if k != "B":
                np.testing.assert_array_equal(d0[k], d1[k])
        b0, b1 = d0["B"], d1["B"]
        assert b0.shape == b1.shape
        v1 = np.all(np.isfinite(b1), axis=2)
        f1 = np.sqrt(np.sum(b1[v1] ** 2, axis=1))
        assert float(np.min(f1)) >= 18000.0
        assert float(np.max(f1)) <= 75000.0
        np.testing.assert_array_equal(b0[v1], b1[v1])

