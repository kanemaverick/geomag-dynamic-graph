"""Unit tests for events.py: Dst first-crossing rules, overlap flags, quiet & at-risk matching."""

from __future__ import annotations

import numpy as np
import pytest

from geomag_physics.events import (
    detect_dst_first_crossings,
    match_at_risk_controls,
    match_quiet_controls,
)


def _make_synthetic_dst_series() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 60 days in 2023 (1440 hours)
    n_t = 24 * 60
    time = np.arange(
        np.datetime64("2023-02-01T00", "h"),
        np.datetime64("2023-02-01T00", "h") + np.timedelta64(n_t, "h"),
        np.timedelta64(1, "h"),
    )
    dst = np.full(n_t, -5.0, dtype=np.float64)
    bz = np.full(n_t, 1.0, dtype=np.float64)

    # Storm 1 at t=200: clean first crossing <= -50 with gradual pre-decline
    dst[197:200] = [-20.0, -30.0, -42.0]
    dst[200:210] = [-60.0, -110.0, -90.0, -70.0, -55.0, -40.0, -30.0, -20.0, -15.0, -10.0]
    bz[196:202] = -12.0

    # Storm 2 at t=235 (only 35h after Storm 1, after 25h > -50 -> qualifies raw, overlaps 48h!)
    dst[232:235] = [-15.0, -28.0, -40.0]
    dst[235:238] = [-58.0, -52.0, -35.0]
    bz[232:236] = -8.0

    # Storm 3 at t=500: clean isolated event, does NOT cross -100
    dst[497:500] = [-10.0, -25.0, -38.0]
    dst[500:505] = [-65.0, -72.0, -55.0, -30.0, -15.0]
    bz[497:502] = -10.0

    # False positive guard at t=700: missing Dst at t=695 (within prior 24h) -> must NOT trigger!
    dst[695] = np.nan
    dst[700] = -80.0

    # Non-event at-risk episode around t=900 (Dst dips to -40, falling, southward Bz, never crosses -50)
    dst[897:901] = [-18.0, -29.0, -40.0, -35.0]
    bz[897:901] = -9.0

    return time, dst, bz


def test_detect_dst_first_crossings_and_overlap_flags() -> None:
    time, dst, bz = _make_synthetic_dst_series()
    ev50 = detect_dst_first_crossings(
        time, dst, threshold=-50.0, start_time="2023-02-01T00", end_time="2023-04-02T00", bz=bz
    )
    assert list(ev50["t_idx"]) == [200, 235, 500]
    assert list(ev50["is_nonoverlap_48h"]) == [True, False, True]
    assert list(ev50["overlaps_prev_48h"]) == [False, True, False]
    # Verify per-event Dst-3..-1 and Dst0 columns
    row0 = ev50.iloc[0]
    assert row0["dst_m3"] == pytest.approx(-20.0)
    assert row0["dst_m2"] == pytest.approx(-30.0)
    assert row0["dst_m1"] == pytest.approx(-42.0)
    assert row0["dst_0"] == pytest.approx(-60.0)
    assert bool(row0["dst_m1_le_m30"]) is True
    assert bool(row0["dst_falling_m3_to_m1"]) is True

    # Secondary -100 threshold should only trigger at t=201
    ev100 = detect_dst_first_crossings(
        time, dst, threshold=-100.0, start_time="2023-02-01T00", end_time="2023-04-02T00", bz=bz
    )
    assert list(ev100["t_idx"]) == [201]


def test_match_quiet_and_at_risk_controls() -> None:
    time, dst, bz = _make_synthetic_dst_series()
    ev50 = detect_dst_first_crossings(
        time, dst, threshold=-50.0, start_time="2023-02-01T00", end_time="2023-04-02T00", bz=bz
    )
    ev50_nonov = ev50[ev50["is_nonoverlap_48h"]].copy()

    quiet_ctrl = match_quiet_controls(
        ev50_nonov,
        time,
        dst,
        all_storm_t_indices=ev50["t_idx"].to_numpy(),
        start_time="2023-02-01T00",
        end_time="2023-04-02T00",
    )
    assert len(quiet_ctrl) == 2
    assert bool(quiet_ctrl["matched"].all())
    # Exact UT match and quiet Dst > -20 throughout [-36, +24]
    for _, row in quiet_ctrl.iterrows():
        ev_ut = int(ev50_nonov.loc[ev50_nonov["event_id"] == row["event_id"], "ut_hour"].iloc[0])
        assert int(row["ut_hour"]) == ev_ut
        assert float(row["control_min_dst_window"]) > -20.0
        # Must stay >= 72h away from every storm
        assert np.min(np.abs(ev50["t_idx"].to_numpy() - int(row["control_t_idx"]))) >= 72
    # Controls must be >= 48h apart from each other
    assert abs(int(quiet_ctrl.iloc[0]["control_t_idx"]) - int(quiet_ctrl.iloc[1]["control_t_idx"])) >= 48

    # At-risk control matching should pick up the disturbed non-crossing episode around t=900 (control_t_idx=900)
    at_risk = match_at_risk_controls(
        ev50_nonov,
        time,
        dst,
        bz,
        all_storm_t_indices=ev50["t_idx"].to_numpy(),
        threshold_nt=-50.0,
        start_time="2023-02-01T00",
        end_time="2023-04-02T00",
    )
    assert len(at_risk) == 2
    assert bool(at_risk["matched"].all())
    # The deeper event (dst_m1=-42) should match right onto control_t_idx=900 (dst_m1=-40)!
    row_deep = at_risk.loc[at_risk["event_id"] == 1].iloc[0]
    assert int(row_deep["control_t_idx"]) == 900
    assert float(row_deep["control_dst_m1"]) == pytest.approx(-40.0)
