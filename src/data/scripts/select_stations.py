#!/usr/bin/env python3
"""Deterministic, leak-free global geomagnetic observatory selection.

Strictly uses ONLY training-period (2012-2021) availability and observatory
metadata from WDC Edinburgh. Validation (2022) and test (2023-2024) periods are
NEVER inspected during station selection.

Excludes the 4 Kyoto Dst constituent observatories: HER, HON, KAK, SJG.

Computes Centered Dipole (MAG) coordinates (mlat, mlon) using the IGRF-13
epoch 2020.0 dipole Gauss coefficients (Alken et al., 2021):
  g10 = -29404.8 nT, g11 = -1450.9 nT, h11 = 4652.5 nT
  -> North geomagnetic dipole pole: lat_p = +80.65 deg, lon_p = -72.68 deg E.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent
RAW_WDC_DIR = DATA_DIR / "raw" / "wdc"

EXCLUDE_DST_STATIONS = {"HER", "HON", "KAK", "SJG"}
TRAIN_YEARS = [str(y) for y in range(2012, 2022)]
MIN_TRAIN_MONTHS = 90       # >= 75% of 120 training months (2012-2021)
MIN_LATE_TRAIN_MONTHS = 6   # >= 6 months in 2020-2021 (within training period)
TARGET_N_STATIONS = 68

# IGRF-13 epoch 2020.0 dipole Gauss coefficients (nT)
IGRF13_2020_G10 = -29404.8
IGRF13_2020_G11 = -1450.9
IGRF13_2020_H11 = 4652.5


def dipole_pole_deg(
    g10: float = IGRF13_2020_G10,
    g11: float = IGRF13_2020_G11,
    h11: float = IGRF13_2020_H11,
) -> tuple[float, float]:
    """Return (lat_p_deg, lon_p_deg) of the Northern Hemisphere geomagnetic dipole pole."""
    b0 = math.sqrt(g10 * g10 + g11 * g11 + h11 * h11)
    # Boreal dipole axis points along (-g11, -h11, -g10)
    lat_p = math.degrees(math.asin(-g10 / b0))
    lon_p = math.degrees(math.atan2(-h11, -g11))
    return lat_p, lon_p


def geo_to_centered_dipole_rotation(
    lat_p_deg: float, lon_p_deg: float
) -> np.ndarray:
    """Return 3x3 orthonormal rotation matrix R_GEO_to_MAG (Laundal & Richmond 2017)."""
    pp = math.radians(lat_p_deg)
    lp = math.radians(lon_p_deg)
    z_m = np.array([math.cos(pp) * math.cos(lp), math.cos(pp) * math.sin(lp), math.sin(pp)], dtype=np.float64)
    y_m = np.array([-math.sin(lp), math.cos(lp), 0.0], dtype=np.float64)
    x_m = np.cross(y_m, z_m)
    return np.vstack([x_m, y_m, z_m])


def geo_to_centered_dipole(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    g10: float = IGRF13_2020_G10,
    g11: float = IGRF13_2020_G11,
    h11: float = IGRF13_2020_H11,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert geographic (lat, lon) in degrees to Centered Dipole (mlat, mlon) in degrees.

    Returns:
        mlat: degrees in [-90, 90]
        mlon: degrees in [-180, 180)
    """
    lat_p, lon_p = dipole_pole_deg(g10, g11, h11)
    rot = geo_to_centered_dipole_rotation(lat_p, lon_p)

    lat_r = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon_r = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    r_geo = np.stack(
        [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)],
        axis=-1,
    )
    r_mag = r_geo @ rot.T
    mlat = np.rad2deg(np.arcsin(np.clip(r_mag[..., 2], -1.0, 1.0)))
    mlon = np.rad2deg(np.arctan2(r_mag[..., 1], r_mag[..., 0]))
    return mlat, mlon


def compute_mlt_from_mlon(
    time_utc: np.ndarray,
    mlon_deg: np.ndarray,
    g10: float = IGRF13_2020_G10,
    g11: float = IGRF13_2020_G11,
    h11: float = IGRF13_2020_H11,
) -> np.ndarray:
    """Compute consistent Centered-Dipole Magnetic Local Time (hours in [0, 24)).

    Uses the subsolar unit vector rotated by the same R_GEO_to_MAG matrix:
      MLT = (12.0 + (mlon_station - mlon_subsolar(t)) / 15.0) mod 24.0
    Note: time_utc is interval start; for hourly mean center use time_utc + 30 min.
    """
    t_sec = time_utc.astype("datetime64[s]").astype(np.int64).astype(np.float64)
    # Days since J2000.0 (2000-01-01T12:00:00Z = 946728000 Unix s)
    d = (t_sec - 946728000.0) / 86400.0
    # Low-precision solar coordinates (USNO / Astronomical Almanac, accuracy ~0.01 deg)
    g_anom = np.deg2rad((357.529 + 0.98560028 * d) % 360.0)
    q = (280.459 + 0.98564736 * d) % 360.0
    lam_sun = np.deg2rad((q + 1.915 * np.sin(g_anom) + 0.020 * np.sin(2.0 * g_anom)) % 360.0)
    eps = np.deg2rad(23.439 - 0.00000036 * d)
    # Right ascension & declination
    ra = np.arctan2(np.cos(eps) * np.sin(lam_sun), np.cos(lam_sun))
    dec = np.arcsin(np.sin(eps) * np.sin(lam_sun))
    # Greenwich Mean Sidereal Time (radians)
    gmst_deg = (280.46061837 + 360.98564736629 * d) % 360.0
    subsolar_lon_deg = (np.rad2deg(ra) - gmst_deg + 180.0) % 360.0 - 180.0
    subsolar_lat_deg = np.rad2deg(dec)
    _, mlon_sun = geo_to_centered_dipole(subsolar_lat_deg, subsolar_lon_deg, g10, g11, h11)
    # Broadcast (T, 1) with (1, N) if 1D inputs
    mlon_s = np.asarray(mlon_sun, dtype=np.float64)
    mlon_st = np.asarray(mlon_deg, dtype=np.float64)
    if mlon_s.ndim == 1 and mlon_st.ndim == 1:
        mlt = (12.0 + (mlon_st[None, :] - mlon_s[:, None]) / 15.0) % 24.0
    else:
        mlt = (12.0 + (mlon_st - mlon_s) / 15.0) % 24.0
    return mlt


def _get_latest_location(rec: dict) -> tuple[float, float, float | None, str | None] | None:
    locs = rec.get("locations") or []
    if not locs:
        return None
    active = [l for l in locs if l.get("valid_to") is None]
    cand = active[-1] if active else sorted(locs, key=lambda l: l.get("valid_from") or "")[-1]
    if cand.get("latitude") is None or cand.get("longitude") is None:
        return None
    lat = float(cand["latitude"])
    lon = float(cand["longitude"])
    if lon > 180.0:
        lon -= 360.0
    elev = None
    if cand.get("elevation") not in (None, ""):
        try:
            elev = float(cand["elevation"])
        except ValueError:
            elev = None
    return lat, lon, elev, cand.get("geodetic_datum")


def _gc_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    c = max(-1.0, min(1.0, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)))
    return math.degrees(math.acos(c))


def select_stations() -> dict:
    meta_raw = json.loads((RAW_WDC_DIR / "observatory_metadata.json").read_text(encoding="utf-8"))["data"]
    avail_raw = json.loads((RAW_WDC_DIR / "availability_hour_2012_2024.json").read_text(encoding="utf-8"))
    meta_by_code = {r["observatory_iaga_code"].upper(): r for r in meta_raw}

    # IMPORTANT: Strip all non-training years immediately so selection is strictly leak-free
    train_avail = {
        code_l.upper(): {y: len(ymap.get(y, {}).get("months", [])) for y in TRAIN_YEARS}
        for code_l, ymap in avail_raw.items()
    }

    candidates = []
    excluded_dst_found = []
    for code, ycounts in sorted(train_avail.items()):
        if code in EXCLUDE_DST_STATIONS:
            excluded_dst_found.append(code)
            continue
        if code not in meta_by_code:
            continue
        rec = meta_by_code[code]
        loc = _get_latest_location(rec)
        if loc is None:
            continue
        tm = sum(ycounts.values())
        late_tm = ycounts["2020"] + ycounts["2021"]
        if tm < MIN_TRAIN_MONTHS or late_tm < MIN_LATE_TRAIN_MONTHS:
            continue

        lat, lon, elev, datum = loc
        mlat, mlon = geo_to_centered_dipole(lat, lon)
        attrs = rec.get("attributes") or {}
        institutes = [
            {
                "name": i.get("institute_name"),
                "abbreviation": i.get("abbreviation"),
                "country": i.get("country"),
            }
            for i in (rec.get("institutes") or [])
            if i.get("observ_rel_valid_to") is None
        ]
        if not institutes and rec.get("institutes"):
            institutes = [
                {
                    "name": i.get("institute_name"),
                    "abbreviation": i.get("abbreviation"),
                    "country": i.get("country"),
                }
                for i in rec["institutes"]
            ]

        candidates.append({
            "code": code,
            "name": attrs.get("name"),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "elevation_m": elev,
            "geodetic_datum": datum,
            "mlat": round(float(mlat), 6),
            "mlon": round(float(mlon), 6),
            "train_months_2012_2021": tm,
            "train_month_coverage": round(tm / 120.0, 6),
            "train_months_by_year": ycounts,
            "intermagnet": len(rec.get("intermagnet") or []) > 0,
            "acknowledgement": attrs.get("acknowledgement"),
            "institutes": institutes,
        })

    # Step 1: Seed 1 best station per non-empty (lat_band, lon_sector) cell
    lat_edges = [-90.0, -50.0, -25.0, 0.0, 25.0, 50.0, 91.0]
    lon_edges = [-180.0, -120.0, -60.0, 0.0, 60.0, 120.0, 181.0]

    def cell_of(c: dict) -> tuple[int, int]:
        lb = next(i for i in range(6) if lat_edges[i] <= c["lat"] < lat_edges[i + 1])
        sb = next(i for i in range(6) if lon_edges[i] <= c["lon"] < lon_edges[i + 1])
        return (lb, sb)

    by_cell: dict[tuple[int, int], list[dict]] = {}
    for c in candidates:
        by_cell.setdefault(cell_of(c), []).append(c)

    selected: list[dict] = []
    sel_codes: set[str] = set()
    for cell in sorted(by_cell.keys()):
        best = sorted(
            by_cell[cell],
            key=lambda x: (-x["train_months_2012_2021"], -int(x["intermagnet"]), x["code"]),
        )[0]
        best["selection_stage"] = f"cell_seed_{cell[0]}_{cell[1]}"
        selected.append(best)
        sel_codes.add(best["code"])

    # Step 2: Greedy spatially-balanced farthest-point selection weighted by train_cov^2
    while len(selected) < TARGET_N_STATIONS:
        rem = [c for c in candidates if c["code"] not in sel_codes]
        if not rem:
            break
        best_c = None
        best_key = None
        for c in rem:
            dmin = min(_gc_deg(c["lat"], c["lon"], s["lat"], s["lon"]) for s in selected)
            score = min(dmin, 30.0) * (c["train_month_coverage"] ** 2)
            key = (round(score, 6), c["train_months_2012_2021"], int(c["intermagnet"]), c["code"])
            if best_key is None or key > best_key:
                best_key = key
                best_c = c
        assert best_c is not None
        best_c["selection_stage"] = "greedy_spatial_coverage"
        selected.append(best_c)
        sel_codes.add(best_c["code"])

    selected.sort(key=lambda x: x["code"])
    lat_p, lon_p = dipole_pole_deg()
    return {
        "selection_policy": {
            "source": "World Data Centre for Geomagnetism (Edinburgh), British Geological Survey",
            "train_period_only": "2012-2021 (120 months); 2022-2024 strictly excluded from selection",
            "excluded_dst_stations": sorted(EXCLUDE_DST_STATIONS),
            "min_train_months": MIN_TRAIN_MONTHS,
            "min_late_train_months_2020_2021": MIN_LATE_TRAIN_MONTHS,
            "target_n_stations": TARGET_N_STATIONS,
            "eligible_candidate_count": len(candidates),
            "occupied_grid_cells": len(by_cell),
            "total_grid_cells": 36,
            "algorithm": "Step 1: select highest training-coverage station in each non-empty 6x6 (lat x lon) cell; Step 2: greedily maximize min(great_circle_dist_deg, 30) * train_cov^2 until N=68.",
        },
        "geomagnetic_coordinate_model": {
            "type": "Centered Dipole (MAG)",
            "reference": "IGRF-13 epoch 2020.0 (Alken et al., 2021, Earth, Planets and Space 73:49); Laundal & Richmond (2017, Space Sci. Rev. 206:27-59)",
            "g10_nT": IGRF13_2020_G10,
            "g11_nT": IGRF13_2020_G11,
            "h11_nT": IGRF13_2020_H11,
            "north_dipole_pole_lat_deg": round(lat_p, 6),
            "north_dipole_pole_lon_deg": round(lon_p, 6),
            "mlt_definition": "MLT = (12 + (mlon_station - mlon_subsolar(t)) / 15) mod 24, where mlon_subsolar(t) rotates the geographic subsolar unit vector with the same R_GEO_to_MAG matrix.",
        },
        "n_selected": len(selected),
        "codes": [s["code"] for s in selected],
        "stations": selected,
    }


def main() -> None:
    result = select_stations()
    out_path = DATA_DIR / "selected_stations.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} with {result['n_selected']} stations.")
    print("Dipole pole:", result["geomagnetic_coordinate_model"]["north_dipole_pole_lat_deg"],
          result["geomagnetic_coordinate_model"]["north_dipole_pole_lon_deg"])
    print("Codes:", ",".join(result["codes"]))


if __name__ == "__main__":
    main()
