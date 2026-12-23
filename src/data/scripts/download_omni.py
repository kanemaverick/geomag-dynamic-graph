#!/usr/bin/env python3
"""Download, verify, and parse NASA SPDF OMNI2 hourly data (2012-2024).

Saves:
  - raw/omni/omni2_YYYY.dat
  - raw/omni/manifest.json (URLs, SHA256, byte sizes, download timestamps)
  - omni.npz (atomic write, allow_pickle=False compatible)
  - omni_audit.json (per-year coverage, summary stats, May 2024 storm verification)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import requests

DATA_DIR = Path(__file__).resolve().parent.parent
RAW_OMNI_DIR = DATA_DIR / "raw" / "omni"
BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
YEARS = list(range(2012, 2025))

# OMNI2 1-indexed WORD -> 0-indexed column and official fill values (from omni2.text)
OMNI_COLS = {
    "year": 0,      # Word 1, I4
    "doy": 1,       # Word 2, I4 (Jan 1 = 1)
    "hour": 2,      # Word 3, I3 (0..23; interval start [HH:00, HH+1:00) UTC)
    "bz": 16,       # Word 17, F6.1, fill 999.9, GSM nT
    "density": 23,  # Word 24, F6.1, fill 999.9, N/cm^3
    "speed": 24,    # Word 25, F6.0, fill 9999., km/s
    "pressure": 28, # Word 29, F6.2, fill 99.99, nPa
    "dst": 40,      # Word 41, I6,   fill 99999, nT (Kyoto)
}

FILL_VALUES = {
    "bz": 999.9,
    "density": 999.9,
    "speed": 9999.0,
    "pressure": 99.99,
    "dst": 99999.0,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, retries: int = 4, timeout: int = 90) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(
                url,
                headers={"User-Agent": "geomag-study-downloader/1.0"},
                timeout=timeout,
                stream=True,
            ) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp, dest)
            return
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def parse_omni_year(path: Path, expected_year: int) -> dict[str, np.ndarray]:
    is_leap = (expected_year % 4 == 0 and expected_year % 100 != 0) or (expected_year % 400 == 0)
    expected_hours = (366 if is_leap else 365) * 24

    times = np.empty(expected_hours, dtype="datetime64[h]")
    bz = np.full(expected_hours, np.nan, dtype=np.float64)
    density = np.full(expected_hours, np.nan, dtype=np.float64)
    speed = np.full(expected_hours, np.nan, dtype=np.float64)
    pressure = np.full(expected_hours, np.nan, dtype=np.float64)
    dst = np.full(expected_hours, np.nan, dtype=np.float64)

    year_start = np.datetime64(f"{expected_year:04d}-01-01T00", "h")
    seen = np.zeros(expected_hours, dtype=bool)

    with path.open("r", encoding="ascii") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 55:
                raise ValueError(f"{path.name}:{line_no} expected 55 columns, got {len(parts)}")
            yr = int(parts[OMNI_COLS["year"]])
            doy = int(parts[OMNI_COLS["doy"]])
            hr = int(parts[OMNI_COLS["hour"]])
            if yr != expected_year:
                raise ValueError(f"{path.name}:{line_no} unexpected year {yr} != {expected_year}")
            idx = (doy - 1) * 24 + hr
            if not (0 <= idx < expected_hours):
                raise ValueError(f"{path.name}:{line_no} out-of-range doy={doy}, hr={hr}")
            if seen[idx]:
                raise ValueError(f"{path.name}:{line_no} duplicate timestamp idx={idx}")
            seen[idx] = True
            times[idx] = year_start + np.timedelta64(idx, "h")

            v_bz = float(parts[OMNI_COLS["bz"]])
            v_den = float(parts[OMNI_COLS["density"]])
            v_spd = float(parts[OMNI_COLS["speed"]])
            v_prs = float(parts[OMNI_COLS["pressure"]])
            v_dst = float(parts[OMNI_COLS["dst"]])

            if abs(v_bz - FILL_VALUES["bz"]) > 1e-6:
                bz[idx] = v_bz
            if abs(v_den - FILL_VALUES["density"]) > 1e-6:
                density[idx] = v_den
            if abs(v_spd - FILL_VALUES["speed"]) > 1e-6:
                speed[idx] = v_spd
            if abs(v_prs - FILL_VALUES["pressure"]) > 1e-6:
                pressure[idx] = v_prs
            if abs(v_dst - FILL_VALUES["dst"]) > 1e-6:
                dst[idx] = v_dst

    if not np.all(seen):
        missing = int(np.sum(~seen))
        raise ValueError(f"{path.name} missing {missing} hourly records out of {expected_hours}")

    return {
        "time": times,
        "bz": bz,
        "density": density,
        "speed": speed,
        "pressure": pressure,
        "dst": dst,
    }


def save_npz_atomic(dest: Path, **arrays: np.ndarray) -> None:
    tmp = dest.with_name(dest.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, dest)


def main() -> None:
    RAW_OMNI_DIR.mkdir(parents=True, exist_ok=True)
    manifest_files = []
    yearly_chunks = []

    # Download missing years in parallel (I/O bound, gzip-compressed via requests)
    to_download = []
    for year in YEARS:
        fname = f"omni2_{year}.dat"
        url = f"{BASE_URL}/{fname}"
        dest = RAW_OMNI_DIR / fname
        if not dest.exists() or dest.stat().st_size == 0:
            to_download.append((year, url, dest))

    if to_download:
        print(f"Downloading {len(to_download)} OMNI2 yearly files in parallel (4 workers)...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(download_file, url, dest): (yr, url, dest) for yr, url, dest in to_download}
            for fut in as_completed(futs):
                yr, url, dest = futs[fut]
                fut.result()
                print(f"  Downloaded omni2_{yr}.dat ({dest.stat().st_size:,} bytes)", flush=True)

    for year in YEARS:
        fname = f"omni2_{year}.dat"
        url = f"{BASE_URL}/{fname}"
        dest = RAW_OMNI_DIR / fname
        digest = sha256_file(dest)
        size = dest.stat().st_size
        manifest_files.append({
            "year": year,
            "filename": fname,
            "relative_path": str(dest.relative_to(DATA_DIR)),
            "url": url,
            "bytes": size,
            "sha256": digest,
            "downloaded_utc": dt.datetime.fromtimestamp(dest.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
        })
        yearly_chunks.append(parse_omni_year(dest, year))

    # Concatenate and verify strictly contiguous hourly time grid
    time_arr = np.concatenate([c["time"] for c in yearly_chunks])
    diffs = np.diff(time_arr)
    if not np.all(diffs == np.timedelta64(1, "h")):
        raise RuntimeError("OMNI2 time axis is not strictly contiguous hourly!")

    out = {
        "time": time_arr,
        "dst": np.concatenate([c["dst"] for c in yearly_chunks]),
        "bz": np.concatenate([c["bz"] for c in yearly_chunks]),
        "speed": np.concatenate([c["speed"] for c in yearly_chunks]),
        "density": np.concatenate([c["density"] for c in yearly_chunks]),
        "pressure": np.concatenate([c["pressure"] for c in yearly_chunks]),
    }

    omni_npz_path = DATA_DIR / "omni.npz"
    save_npz_atomic(omni_npz_path, **out)

    # Verify reload with allow_pickle=False
    with np.load(omni_npz_path, allow_pickle=False) as loaded:
        assert list(loaded.files) == list(out.keys())
        assert loaded["time"].dtype == np.dtype("datetime64[h]")
        assert len(loaded["time"]) == len(time_arr)

    # Audit per year and May 2024 Gannon storm
    vars_list = ["dst", "bz", "speed", "density", "pressure"]
    per_year_audit = {}
    years_of_time = time_arr.astype("datetime64[Y]").astype(int) + 1970
    for year in YEARS:
        mask = years_of_time == year
        row = {"n_hours": int(np.sum(mask))}
        for v in vars_list:
            arr = out[v][mask]
            valid = ~np.isnan(arr)
            row[v] = {
                "valid_hours": int(np.sum(valid)),
                "coverage": float(np.mean(valid)),
                "min": float(np.nanmin(arr)) if np.any(valid) else None,
                "max": float(np.nanmax(arr)) if np.any(valid) else None,
            }
        per_year_audit[str(year)] = row

    # May 2024 minimum Dst check
    may2024_mask = (time_arr >= np.datetime64("2024-05-01T00", "h")) & (
        time_arr < np.datetime64("2024-06-01T00", "h")
    )
    may2024_dst = out["dst"][may2024_mask]
    may2024_time = time_arr[may2024_mask]
    min_idx = int(np.nanargmin(may2024_dst))
    may2024_min = {
        "time_utc_interval_start": str(may2024_time[min_idx]),
        "dst_nT": float(may2024_dst[min_idx]),
        "bz_nT": None if np.isnan(out["bz"][may2024_mask][min_idx]) else float(out["bz"][may2024_mask][min_idx]),
        "speed_km_s": None if np.isnan(out["speed"][may2024_mask][min_idx]) else float(out["speed"][may2024_mask][min_idx]),
        "pressure_nPa": None if np.isnan(out["pressure"][may2024_mask][min_idx]) else float(out["pressure"][may2024_mask][min_idx]),
    }

    # Global extremes across 2012-2024
    overall_stats = {}
    for v in vars_list:
        arr = out[v]
        valid = ~np.isnan(arr)
        overall_stats[v] = {
            "valid_hours": int(np.sum(valid)),
            "total_hours": int(len(arr)),
            "coverage": float(np.mean(valid)),
            "min": float(np.nanmin(arr)),
            "p01": float(np.nanpercentile(arr, 1)),
            "median": float(np.nanmedian(arr)),
            "p99": float(np.nanpercentile(arr, 99)),
            "max": float(np.nanmax(arr)),
        }

    # Top 10 lowest Dst hours (separated by at least 72h to identify distinct storms)
    dst_copy = out["dst"].copy()
    storms = []
    for _ in range(10):
        idx = int(np.nanargmin(dst_copy))
        val = float(dst_copy[idx])
        if np.isnan(val):
            break
        storms.append({
            "time_utc_interval_start": str(time_arr[idx]),
            "dst_nT": val,
        })
        lo = max(0, idx - 72)
        hi = min(len(dst_copy), idx + 73)
        dst_copy[lo:hi] = np.nan

    manifest = {
        "source": "NASA/GSFC Space Physics Data Facility (SPDF) OMNI2 Low-Resolution Hourly Dataset",
        "documentation_urls": [
            "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text",
            "https://omniweb.gsfc.nasa.gov/html/ow_data.html",
        ],
        "files": manifest_files,
        "omni_npz_sha256": sha256_file(omni_npz_path),
    }
    (RAW_OMNI_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    audit = {
        "time_start_utc": str(time_arr[0]),
        "time_end_utc": str(time_arr[-1]),
        "total_hours": int(len(time_arr)),
        "time_convention": "UTC interval start; e.g. 2024-05-11T02 represents hourly mean over [02:00, 03:00) UTC, publishable at 03:00 UTC.",
        "dst_status_per_nasa_ow_data": {
            "final": "2012-01-01 to 2020-12-31",
            "provisional": "2021-01-01 to 2024-12-31 (and through 2026-10-31 in SPDF OMNI2)",
        },
        "overall": overall_stats,
        "may_2024_min_dst": may2024_min,
        "top_10_storms_min_dst": storms,
        "per_year": per_year_audit,
    }
    (DATA_DIR / "omni_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Saved {omni_npz_path} ({omni_npz_path.stat().st_size / 1e6:.2f} MB), T={len(time_arr)}")
    print(f"May 2024 minimum Dst: {may2024_min}")
    for v in vars_list:
        s = overall_stats[v]
        print(f"  {v:8s}: cov={s['coverage']*100:6.2f}%, min={s['min']:8.2f}, med={s['median']:8.2f}, max={s['max']:8.2f}")


if __name__ == "__main__":
    main()
