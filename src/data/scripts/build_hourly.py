#!/usr/bin/env python3
"""Parse WDC Edinburgh hourly CSV zips + NASA OMNI2 omni.npz, audit data quality,
and atomically write the shared dataset study/data/hourly.npz.

Outputs:
  - hourly.npz (atomic write, allow_pickle=False)
  - wdc_audit.json (detailed parsing, orientation, timestamp, sentinel, F-check, jump/spike audit)
  - station_summary.csv (68 stations metadata, coordinates, coverage, acknowledgements)
  - yearly_coverage.csv (68 stations x 13 years coverage matrix)
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import zipfile

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent
RAW_WDC_DIR = DATA_DIR / "raw" / "wdc"
ZIPS_DIR = RAW_WDC_DIR / "zips"

START_H = np.datetime64("2012-01-01T00", "h")
END_H = np.datetime64("2024-12-31T23", "h")
YEARS = list(range(2012, 2025))

SENTINEL_VALUES = (99999.0, 999999.0, 88888.0, -99999.0, -999999.0)
MAX_PHYSICAL_FIELD_NT = 80000.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_float_or_sentinel(raw: str, is_angle_deg: bool = False) -> tuple[float, bool]:
    """Return (value, is_sentinel_or_missing). Missing/sentinel returns (nan, True)."""
    s = raw.strip()
    if not s:
        return math.nan, True
    try:
        v = float(s)
    except ValueError:
        return math.nan, True
    if not math.isfinite(v):
        return math.nan, True
    for sv in SENTINEL_VALUES:
        if abs(v - sv) < 1e-3:
            return math.nan, True
    if is_angle_deg:
        if abs(v) > 360.0:
            return math.nan, True
    else:
        if abs(v) >= MAX_PHYSICAL_FIELD_NT:
            return math.nan, True
    return v, False


def parse_timestamp_to_hour_index(
    ts_str: str,
    start_unix_h: int,
    n_hours: int,
    ts_stats: dict[str, int],
) -> int | None:
    s = ts_str.strip().replace("T", " ").rstrip("Z")
    # Expected "YYYY-MM-DD HH:MM:SS" (optionally with fractional seconds)
    if "." in s:
        s = s.split(".", 1)[0]
    try:
        t = dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        ts_stats["unparseable"] += 1
        return None

    if t.minute == 0 and t.second == 0:
        ts_stats["minute_00"] += 1
    elif t.minute == 30 and t.second == 0:
        ts_stats["minute_30_floored"] += 1
        t = t.replace(minute=0, second=0)
    else:
        ts_stats["other_minute"] += 1
        return None

    unix_h = int(t.timestamp()) // 3600
    idx = unix_h - start_unix_h
    if 0 <= idx < n_hours:
        return idx
    ts_stats["out_of_range"] += 1
    return None


def parse_station_zips(
    code: str,
    zip_paths: list[Path],
    start_unix_h: int,
    n_hours: int,
) -> tuple[np.ndarray, dict]:
    """Parse all CSVs inside zip_paths for one observatory into (T, 3) float64 array [X, Y, Z]."""
    arr = np.full((n_hours, 3), np.nan, dtype=np.float64)
    seen = np.zeros(n_hours, dtype=bool)

    orientations: dict[str, int] = {}
    qualities: dict[str, int] = {}
    ts_stats = {"minute_00": 0, "minute_30_floored": 0, "other_minute": 0, "unparseable": 0, "out_of_range": 0}
    sentinel_count = 0
    duplicate_exact = 0
    duplicate_conflict = 0
    f_diffs: list[float] = []
    d_min: float | None = None
    d_max: float | None = None
    ack_text = ""
    csv_files_parsed = 0
    data_usage_lines: set[str] = set()

    for zp in zip_paths:
        with zipfile.ZipFile(zp, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith(".ack"):
                    ack_text = zf.read(member).decode("utf-8", errors="replace").strip()
                    continue
                if not member.lower().endswith(".csv"):
                    continue
                csv_files_parsed += 1
                raw_text = zf.read(member).decode("utf-8", errors="replace")
                lines = raw_text.splitlines()

                # Parse metadata comments
                quality = "Unknown"
                header_idx = None
                for i, ln in enumerate(lines):
                    ls = ln.strip()
                    if not ls:
                        continue
                    if ls.startswith("#"):
                        m_q = re.search(r"Data Quality:\s*(.+)", ls, re.I)
                        if m_q:
                            quality = m_q.group(1).strip()
                        m_u = re.search(r"Data Usage:\s*(.+)", ls, re.I)
                        if m_u:
                            data_usage_lines.add(m_u.group(1).strip())
                        continue
                    header_idx = i
                    break

                if header_idx is None:
                    continue

                qualities[quality] = qualities.get(quality, 0) + 1
                reader = csv.reader(io.StringIO("\n".join(lines[header_idx:])))
                header = [c.strip().upper() for c in next(reader)]
                col_idx = {name: idx for idx, name in enumerate(header)}

                if "DATETIME" not in col_idx:
                    raise ValueError(f"{code} {member}: missing DATETIME column in {header}")
                dt_i = col_idx["DATETIME"]

                if {"X", "Y", "Z"}.issubset(col_idx):
                    orient = "XYZF" if "F" in col_idx else "XYZ"
                elif {"H", "D", "Z"}.issubset(col_idx):
                    orient = "HDZF" if "F" in col_idx else "HDZ"
                else:
                    raise ValueError(f"{code} {member}: unrecognized component columns {header}")
                orientations[orient] = orientations.get(orient, 0) + 1
                f_i = col_idx.get("F")

                for row in reader:
                    if not row or len(row) <= dt_i:
                        continue
                    idx = parse_timestamp_to_hour_index(row[dt_i], start_unix_h, n_hours, ts_stats)
                    if idx is None:
                        continue

                    if orient.startswith("XYZ"):
                        x, sx = parse_float_or_sentinel(row[col_idx["X"]])
                        y, sy = parse_float_or_sentinel(row[col_idx["Y"]])
                        z, sz = parse_float_or_sentinel(row[col_idx["Z"]])
                        sentinel_count += int(sx) + int(sy) + int(sz)
                    else:
                        h_val, sh = parse_float_or_sentinel(row[col_idx["H"]])
                        d_val, sd = parse_float_or_sentinel(row[col_idx["D"]], is_angle_deg=True)
                        z, sz = parse_float_or_sentinel(row[col_idx["Z"]])
                        sentinel_count += int(sh) + int(sd) + int(sz)
                        if not sd:
                            d_min = d_val if d_min is None else min(d_min, d_val)
                            d_max = d_val if d_max is None else max(d_max, d_val)
                        if not sh and not sd:
                            d_rad = math.radians(d_val)
                            x = h_val * math.cos(d_rad)
                            y = h_val * math.sin(d_rad)
                        else:
                            x, y = math.nan, math.nan

                    if f_i is not None and f_i < len(row):
                        f_val, sf = parse_float_or_sentinel(row[f_i])
                        if not sf and math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                            f_calc = math.sqrt(x * x + y * y + z * z)
                            f_diffs.append(abs(f_calc - f_val))

                    if seen[idx]:
                        prev = arr[idx]
                        cur = np.array([x, y, z], dtype=np.float64)
                        same = np.all((np.isnan(prev) & np.isnan(cur)) | (np.abs(prev - cur) < 0.05))
                        if same:
                            duplicate_exact += 1
                        else:
                            duplicate_conflict += 1
                        continue

                    seen[idx] = True
                    arr[idx, 0] = x
                    arr[idx, 1] = y
                    arr[idx, 2] = z

    f_audit = None
    if f_diffs:
        fd = np.asarray(f_diffs, dtype=np.float64)
        f_audit = {
            "n_checked": int(len(fd)),
            "median_abs_diff_nT": round(float(np.median(fd)), 4),
            "p999_abs_diff_nT": round(float(np.percentile(fd, 99.9)), 4),
            "max_abs_diff_nT": round(float(np.max(fd)), 4),
            "count_gt_50nT": int(np.sum(fd > 50.0)),
        }

    info = {
        "csv_files_parsed": csv_files_parsed,
        "orientations": orientations,
        "data_qualities": qualities,
        "timestamp_stats": ts_stats,
        "sentinel_component_count": sentinel_count,
        "duplicate_exact": duplicate_exact,
        "duplicate_conflict": duplicate_conflict,
        "hdzf_d_deg_range": [d_min, d_max] if d_min is not None else None,
        "f_consistency": f_audit,
        "data_usage_headers": sorted(data_usage_lines),
        "ack_text": ack_text,
    }
    return arr, info


def audit_station_jumps(
    code: str,
    b_station: np.ndarray,
    time_arr: np.ndarray,
    dst: np.ndarray,
    mlat: float,
) -> dict:
    """Audit hourly jumps, isolated 1-hour spikes, and quiet-time baseline steps."""
    comp_names = ("X", "Y", "Z")
    max_abs_db = {}
    large_jumps_gt_1000 = []
    isolated_spikes = []
    quiet_steps = []

    for c_i, cname in enumerate(comp_names):
        v = b_station[:, c_i]
        dv = np.diff(v)
        valid_dv = np.isfinite(dv)
        if not np.any(valid_dv):
            max_abs_db[cname] = None
            continue
        abs_dv = np.abs(dv)
        max_abs_db[cname] = round(float(np.nanmax(abs_dv)), 2)

        # Large hourly jumps > 1000 nT
        big_idxs = np.where(valid_dv & (abs_dv > 1000.0))[0]
        for idx in big_idxs[:25]:
            t_idx = int(idx + 1)
            large_jumps_gt_1000.append({
                "component": cname,
                "time_utc": str(time_arr[t_idx]),
                "prev_nT": round(float(v[t_idx - 1]), 2),
                "curr_nT": round(float(v[t_idx]), 2),
                "delta_nT": round(float(dv[idx]), 2),
                "dst_nT": None if np.isnan(dst[t_idx]) else float(dst[t_idx]),
            })

        # Isolated 1-hour spikes: |B(t)-B(t-1)| > 1500 & |B(t+1)-B(t)| > 1500 & |B(t+1)-B(t-1)| < 300
        if len(v) >= 3:
            d_prev = v[1:-1] - v[:-2]
            d_next = v[2:] - v[1:-1]
            d_span = v[2:] - v[:-2]
            spike_mask = (
                np.isfinite(d_prev)
                & np.isfinite(d_next)
                & (np.abs(d_prev) > 1500.0)
                & (np.abs(d_next) > 1500.0)
                & (np.sign(d_prev) == -np.sign(d_next))
                & (np.abs(d_span) < 300.0)
            )
            for s_i in np.where(spike_mask)[0]:
                t_idx = int(s_i + 1)
                isolated_spikes.append({
                    "component": cname,
                    "time_utc": str(time_arr[t_idx]),
                    "prev_nT": round(float(v[t_idx - 1]), 2),
                    "curr_nT": round(float(v[t_idx]), 2),
                    "next_nT": round(float(v[t_idx + 1]), 2),
                    "dst_nT": None if np.isnan(dst[t_idx]) else float(dst[t_idx]),
                })

        # Quiet-time persistent baseline step candidate (|mlat| < 55 deg, Dst > -30 nT, |dv| > 300 nT,
        # and median(24h after) - median(24h before) > 300 nT)
        if abs(mlat) < 55.0:
            step_cands = np.where(valid_dv & (abs_dv > 300.0))[0]
            for idx in step_cands:
                t_idx = int(idx + 1)
                if not np.isnan(dst[t_idx]) and dst[t_idx] <= -30.0:
                    continue
                lo = max(0, t_idx - 24)
                hi = min(len(v), t_idx + 24)
                pre = v[lo:t_idx]
                post = v[t_idx:hi]
                if np.sum(np.isfinite(pre)) >= 12 and np.sum(np.isfinite(post)) >= 12:
                    med_shift = float(np.nanmedian(post) - np.nanmedian(pre))
                    if abs(med_shift) > 300.0:
                        quiet_steps.append({
                            "component": cname,
                            "time_utc": str(time_arr[t_idx]),
                            "delta_1h_nT": round(float(dv[idx]), 2),
                            "median_24h_shift_nT": round(med_shift, 2),
                            "dst_nT": None if np.isnan(dst[t_idx]) else float(dst[t_idx]),
                        })

    return {
        "max_abs_dB_1h_nT": max_abs_db,
        "count_jumps_gt_1000nT": len(large_jumps_gt_1000),
        "sample_jumps_gt_1000nT": large_jumps_gt_1000[:10],
        "isolated_spikes": isolated_spikes,
        "quiet_baseline_step_candidates": quiet_steps,
    }


def save_npz_atomic(dest: Path, **arrays: np.ndarray) -> None:
    tmp = dest.with_name(dest.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, dest)


def main() -> None:
    sel = json.loads((DATA_DIR / "selected_stations.json").read_text(encoding="utf-8"))
    stations: list[dict] = sel["stations"]
    codes = [s["code"] for s in stations]
    n_stations = len(codes)

    # Load OMNI2
    omni_path = DATA_DIR / "omni.npz"
    if not omni_path.exists():
        raise FileNotFoundError(f"Missing {omni_path}; run scripts/download_omni.py first.")
    with np.load(omni_path, allow_pickle=False) as omni:
        time_arr = omni["time"].copy()
        dst = omni["dst"].astype(np.float64)
        bz = omni["bz"].astype(np.float64)
        speed = omni["speed"].astype(np.float64)
        density = omni["density"].astype(np.float64)
        pressure = omni["pressure"].astype(np.float64)

    assert time_arr[0] == START_H and time_arr[-1] == END_H
    assert np.all(np.diff(time_arr) == np.timedelta64(1, "h"))
    n_hours = len(time_arr)
    start_unix_h = int(time_arr[0].astype("datetime64[s]").astype(np.int64)) // 3600

    # Load optional QD coordinates for cross-check
    qd_map: dict[str, tuple[float, float]] = {}
    qd_path = RAW_WDC_DIR / "qd_coords_2018.geojson"
    if qd_path.exists():
        try:
            qd_gj = json.loads(qd_path.read_text(encoding="utf-8"))
            for feat in qd_gj.get("features", []):
                props = feat.get("properties") or {}
                c = (props.get("iaga_code") or props.get("code") or "").upper()
                qlat = props.get("qd_latitude") if props.get("qd_latitude") is not None else props.get("qdlat")
                qlon = props.get("qd_longitude") if props.get("qd_longitude") is not None else props.get("qdlon")
                if c and qlat is not None and qlon is not None:
                    qd_map[c] = (float(qlat), float(qlon))
        except Exception as exc:
            print(f"Warning: could not parse qd_coords_2018.geojson: {exc}")

    # Load optional discontinuities catalogue
    disc_by_code: dict[str, list[dict]] = {}
    disc_path = RAW_WDC_DIR / "annual_means_discontinuities.json"
    if disc_path.exists():
        try:
            disc_raw = json.loads(disc_path.read_text(encoding="utf-8"))
            items = disc_raw.get("data", disc_raw) if isinstance(disc_raw, dict) else disc_raw
            if isinstance(items, list):
                for item in items:
                    c = (item.get("observatory_iaga_code") or item.get("iaga_code") or "").upper()
                    if c:
                        disc_by_code.setdefault(c, []).append(item)
        except Exception as exc:
            print(f"Warning: could not parse annual_means_discontinuities.json: {exc}")

    B = np.full((n_hours, n_stations, 3), np.nan, dtype=np.float64)
    lat_arr = np.array([s["lat"] for s in stations], dtype=np.float64)
    lon_arr = np.array([s["lon"] for s in stations], dtype=np.float64)
    mlat_arr = np.array([s["mlat"] for s in stations], dtype=np.float64)
    mlon_arr = np.array([s["mlon"] for s in stations], dtype=np.float64)
    codes_arr = np.array(codes, dtype="<U3")

    years_of_time = time_arr.astype("datetime64[Y]").astype(int) + 1970
    train_mask = (years_of_time >= 2012) & (years_of_time <= 2021)
    val_mask = years_of_time == 2022
    test_mask = (years_of_time >= 2023) & (years_of_time <= 2024)

    station_audits = {}
    summary_rows = []
    yearly_rows = []

    print(f"Parsing WDC zips for {n_stations} stations (T={n_hours} hours)...", flush=True)
    for i, s in enumerate(stations):
        code = s["code"]
        zips = sorted(ZIPS_DIR.glob(f"{code}_*.zip"))
        if not zips:
            raise FileNotFoundError(f"No zip files found for station {code} in {ZIPS_DIR}")
        b_st, parse_info = parse_station_zips(code, zips, start_unix_h, n_hours)
        B[:, i, :] = b_st

        # Valid hour = all 3 components (X, Y, Z) finite
        valid_xyz = np.all(np.isfinite(b_st), axis=1)
        jump_audit = audit_station_jumps(code, b_st, time_arr, dst, s["mlat"])

        yr_cov = {}
        for yr in YEARS:
            m = years_of_time == yr
            yr_cov[str(yr)] = round(float(np.mean(valid_xyz[m])), 6)

        train_cov = float(np.mean(valid_xyz[train_mask]))
        val_cov = float(np.mean(valid_xyz[val_mask]))
        test_cov = float(np.mean(valid_xyz[test_mask]))
        all_cov = float(np.mean(valid_xyz))

        # Relevant 2012-2024 official discontinuities
        official_disc = [
            d for d in disc_by_code.get(code, [])
            if any(str(y) in json.dumps(d) for y in YEARS)
        ]

        station_audits[code] = {
            "name": s["name"],
            "lat": s["lat"],
            "lon": s["lon"],
            "mlat_centered_dipole": s["mlat"],
            "mlon_centered_dipole": s["mlon"],
            "qd_2018_coords": list(qd_map[code]) if code in qd_map else None,
            "coverage": {
                "train_2012_2021": round(train_cov, 6),
                "val_2022": round(val_cov, 6),
                "test_2023_2024": round(test_cov, 6),
                "overall_2012_2024": round(all_cov, 6),
                "by_year": yr_cov,
            },
            "parse_info": parse_info,
            "jump_audit": jump_audit,
            "official_discontinuities_2012_2024": official_disc,
        }

        inst_str = "; ".join(
            f"{inst.get('name') or inst.get('abbreviation')} ({inst.get('country')})"
            for inst in (s.get("institutes") or [])
        )
        summary_rows.append({
            "code": code,
            "name": s["name"],
            "lat_deg": s["lat"],
            "lon_deg": s["lon"],
            "mlat_deg": s["mlat"],
            "mlon_deg": s["mlon"],
            "qd_mlat_deg": round(qd_map[code][0], 4) if code in qd_map else "",
            "qd_mlon_deg": round(qd_map[code][1], 4) if code in qd_map else "",
            "intermagnet": s["intermagnet"],
            "train_cov_2012_2021": round(train_cov, 4),
            "val_cov_2022": round(val_cov, 4),
            "test_cov_2023_2024": round(test_cov, 4),
            "overall_cov_2012_2024": round(all_cov, 4),
            "orientations": "|".join(f"{k}:{v}" for k, v in sorted(parse_info["orientations"].items())),
            "qualities": "|".join(f"{k}:{v}" for k, v in sorted(parse_info["data_qualities"].items())),
            "sentinel_components": parse_info["sentinel_component_count"],
            "max_abs_dX_nT": jump_audit["max_abs_dB_1h_nT"]["X"],
            "max_abs_dY_nT": jump_audit["max_abs_dB_1h_nT"]["Y"],
            "max_abs_dZ_nT": jump_audit["max_abs_dB_1h_nT"]["Z"],
            "n_isolated_spikes": len(jump_audit["isolated_spikes"]),
            "n_quiet_step_cands": len(jump_audit["quiet_baseline_step_candidates"]),
            "institutes": inst_str,
            "acknowledgement": s.get("acknowledgement") or "",
        })

        yrow = {"code": code}
        for yr in YEARS:
            yrow[str(yr)] = round(yr_cov[str(yr)], 4)
        yrow["train_2012_2021"] = round(train_cov, 4)
        yrow["val_2022"] = round(val_cov, 4)
        yrow["test_2023_2024"] = round(test_cov, 4)
        yrow["overall_2012_2024"] = round(all_cov, 4)
        yearly_rows.append(yrow)

    # Atomic write of shared interface study/data/hourly.npz
    hourly_path = DATA_DIR / "hourly.npz"
    save_npz_atomic(
        hourly_path,
        time=time_arr,
        codes=codes_arr,
        lat=lat_arr,
        lon=lon_arr,
        mlat=mlat_arr,
        mlon=mlon_arr,
        B=B,
        dst=dst,
        bz=bz,
        speed=speed,
        density=density,
        pressure=pressure,
    )

    # Strict reload verification with allow_pickle=False
    with np.load(hourly_path, allow_pickle=False) as check:
        expected_keys = ["time", "codes", "lat", "lon", "mlat", "mlon", "B", "dst", "bz", "speed", "density", "pressure"]
        assert check.files == expected_keys, f"Key mismatch: {check.files}"
        assert check["time"].dtype == np.dtype("datetime64[h]")
        assert check["codes"].dtype.kind == "U"
        assert check["B"].shape == (n_hours, n_stations, 3)
        assert check["dst"].shape == (n_hours,)
        assert np.all(np.diff(check["time"]) == np.timedelta64(1, "h"))
        assert len(set(check["codes"].tolist()) & {"HER", "HON", "KAK", "SJG"}) == 0

    # Aggregate global coverage by year
    valid_all = np.all(np.isfinite(B), axis=2)  # (T, N)
    global_by_year = {}
    for yr in YEARS:
        m = years_of_time == yr
        per_st = np.mean(valid_all[m], axis=0)
        global_by_year[str(yr)] = {
            "mean_station_coverage": round(float(np.mean(per_st)), 4),
            "median_station_coverage": round(float(np.median(per_st)), 4),
            "stations_ge_90pct": int(np.sum(per_st >= 0.90)),
            "stations_ge_50pct": int(np.sum(per_st >= 0.50)),
            "stations_with_any_data": int(np.sum(per_st > 0.0)),
            "mean_active_stations_per_hour": round(float(np.mean(np.sum(valid_all[m], axis=1))), 2),
        }

    # Add aggregate summary row to yearly_coverage.csv
    mean_row = {"code": "MEAN_ALL_68"}
    for yr in YEARS:
        mean_row[str(yr)] = global_by_year[str(yr)]["mean_station_coverage"]
    mean_row["train_2012_2021"] = round(float(np.mean(valid_all[train_mask])), 4)
    mean_row["val_2022"] = round(float(np.mean(valid_all[val_mask])), 4)
    mean_row["test_2023_2024"] = round(float(np.mean(valid_all[test_mask])), 4)
    mean_row["overall_2012_2024"] = round(float(np.mean(valid_all)), 4)
    yearly_rows.append(mean_row)

    # Write CSV tables
    with (DATA_DIR / "station_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with (DATA_DIR / "yearly_coverage.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(yearly_rows[0].keys()))
        w.writeheader()
        w.writerows(yearly_rows)

    # Aggregate orientation & timestamp audit
    total_orients: dict[str, int] = {}
    total_quals: dict[str, int] = {}
    total_ts = {"minute_00": 0, "minute_30_floored": 0, "other_minute": 0, "unparseable": 0, "out_of_range": 0}
    total_spikes = 0
    total_steps = 0
    for ca in station_audits.values():
        for k, v in ca["parse_info"]["orientations"].items():
            total_orients[k] = total_orients.get(k, 0) + v
        for k, v in ca["parse_info"]["data_qualities"].items():
            total_quals[k] = total_quals.get(k, 0) + v
        for k, v in ca["parse_info"]["timestamp_stats"].items():
            total_ts[k] += v
        total_spikes += len(ca["jump_audit"]["isolated_spikes"])
        total_steps += len(ca["jump_audit"]["quiet_baseline_step_candidates"])

    audit_out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hourly_npz_path": "hourly.npz",
        "hourly_npz_bytes": hourly_path.stat().st_size,
        "hourly_npz_sha256": sha256_file(hourly_path),
        "shape": {"T": n_hours, "N": n_stations, "C": 3},
        "time_range_utc": [str(time_arr[0]), str(time_arr[-1])],
        "geomagnetic_coordinate_model": sel["geomagnetic_coordinate_model"],
        "selection_policy": sel["selection_policy"],
        "aggregate_coverage": {
            "train_2012_2021": round(float(np.mean(valid_all[train_mask])), 4),
            "val_2022": round(float(np.mean(valid_all[val_mask])), 4),
            "test_2023_2024": round(float(np.mean(valid_all[test_mask])), 4),
            "overall_2012_2024": round(float(np.mean(valid_all)), 4),
            "by_year": global_by_year,
        },
        "aggregate_format_audit": {
            "orientations_station_months": total_orients,
            "data_qualities_station_months": total_quals,
            "timestamp_label_counts": total_ts,
            "total_isolated_spikes_detected": total_spikes,
            "total_quiet_baseline_step_candidates": total_steps,
        },
        "stations": station_audits,
    }
    (DATA_DIR / "wdc_audit.json").write_text(json.dumps(audit_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nBuilt {hourly_path} ({hourly_path.stat().st_size / 1e6:.2f} MB), SHA256={audit_out['hourly_npz_sha256']}")
    print(f"Coverage: train(2012-21)={audit_out['aggregate_coverage']['train_2012_2021']*100:.2f}%, "
          f"val(2022)={audit_out['aggregate_coverage']['val_2022']*100:.2f}%, "
          f"test(2023-24)={audit_out['aggregate_coverage']['test_2023_2024']*100:.2f}%")
    print("Per-year mean station coverage:")
    for yr in YEARS:
        g = global_by_year[str(yr)]
        print(f"  {yr}: mean={g['mean_station_coverage']*100:5.1f}%, >=90%: {g['stations_ge_90pct']:2d}/68, any: {g['stations_with_any_data']:2d}/68")
    print(f"Orientations: {total_orients}")
    print(f"Qualities: {total_quals}")
    print(f"Timestamps: {total_ts}")
    print(f"Isolated spikes: {total_spikes}, Quiet baseline step candidates: {total_steps}")


if __name__ == "__main__":
    main()
