"""Download WDC Edinburgh 2022 minute-mean geomagnetic data (XYZF) with <=3 concurrency.

Outputs inside <work_root>:
  raw_wdc/<obs>_2022_xyzf.zip
  raw_wdc/esk_2022_03_hdzf_verify.zip   (cross-check H == sqrt(X^2 + Y^2))
  processed/wdc_2022_minute_H.npz       (float32 arrays: H, X, Y on 525,600-min UTC grid)
  metadata/station_metadata.csv
  metadata/download_manifest.csv
  metadata/acknowledgements.txt
  metadata/data_quality_summary.csv
  metadata/hdzf_xyzf_crosscheck.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

from config import (
    DEFAULT_WORK_ROOT,
    MAX_DOWNLOAD_WORKERS,
    PROMPT_CANDIDATE_STATIONS,
    STATION_CODES,
    STUDY_MONTHS,
    STUDY_YEAR,
    WDC_API_BASE,
    classify_dipole_band,
    compute_igrf13_dipole_coords,
)

# Standard 2022 non-leap year minute grid: 365 * 1440 = 525,600 minutes
GRID_START = pd.Timestamp(f"{STUDY_YEAR}-01-01 00:00:00", tz="UTC")
N_MINUTES_YEAR = 365 * 1440
MISSING_SENTINEL_THRESHOLD = 99990.0  # IAGA/WDC missing sentinel is typically 99999.0 or NaN


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_metadata(meta_dir: Path) -> Tuple[dict, dict, dict]:
    """Load or fetch WDC observatory metadata, geojson coordinates, and 2022 availability."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "observatory_metadata.json": (f"{WDC_API_BASE}/metadata/observatory-metadata", {}),
        "wdc_geojson.json": (f"{WDC_API_BASE}/metadata/wdc-geojson/", {}),
        "availability_2022.json": (
            f"{WDC_API_BASE}/data/data-availability/minute",
            {"start_dt": f"{STUDY_YEAR}-01-01", "end_dt": f"{STUDY_YEAR}-12-31"},
        ),
    }
    loaded = {}
    for fname, (url, params) in files.items():
        fpath = meta_dir / fname
        if fpath.exists() and fpath.stat().st_size > 100:
            loaded[fname] = json.loads(fpath.read_text(encoding="utf-8"))
        else:
            r = requests.get(url, params=params, timeout=180)
            r.raise_for_status()
            fpath.write_text(r.text, encoding="utf-8")
            loaded[fname] = r.json()
    return (
        loaded["observatory_metadata.json"],
        loaded["wdc_geojson.json"],
        loaded["availability_2022.json"],
    )


def download_station_zip(
    obs_code: str,
    raw_dir: Path,
    months: List[int],
    orientation: str = "XYZF",
    out_name: str | None = None,
    retries: int = 3,
) -> Dict:
    """Download a single station's zipped minute CSV from WDC Edinburgh."""
    code_l = obs_code.lower()
    fname = out_name or f"{code_l}_{STUDY_YEAR}_{orientation.lower()}.zip"
    out_path = raw_dir / fname
    months_str = ",".join(str(m) for m in months)
    url = f"{WDC_API_BASE}/data/zipped-data/minute/{code_l}"
    params = {
        "years": str(STUDY_YEAR),
        "months": months_str,
        "file_format": "csv",
        "orientation": orientation,
        "group_by": "month",
    }
    req_url = requests.Request("GET", url, params=params).prepare().url

    if out_path.exists() and out_path.stat().st_size > 1000:
        # Verify zip integrity
        try:
            with zipfile.ZipFile(out_path, "r") as zf:
                n_members = len(zf.namelist())
            return {
                "obs_code": obs_code.upper(),
                "orientation": orientation,
                "url": req_url,
                "local_file": f"raw_wdc/{out_path.name}",
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
                "zip_members": n_members,
                "status": "cached",
                "elapsed_s": 0.0,
            }
        except zipfile.BadZipFile:
            out_path.unlink(missing_ok=True)

    last_err = None
    for attempt in range(1, retries + 1):
        t0 = time.time()
        try:
            r = requests.get(url, params=params, timeout=180)
            r.raise_for_status()
            # Validate ZIP before writing
            with zipfile.ZipFile(io.BytesIO(r.content), "r") as zf:
                n_members = len(zf.namelist())
            out_path.write_bytes(r.content)
            elapsed = time.time() - t0
            return {
                "obs_code": obs_code.upper(),
                "orientation": orientation,
                "url": req_url,
                "local_file": f"raw_wdc/{out_path.name}",
                "bytes": len(r.content),
                "sha256": sha256_bytes(r.content),
                "zip_members": n_members,
                "status": f"downloaded_try{attempt}",
                "elapsed_s": round(elapsed, 2),
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(3 * attempt)

    raise RuntimeError(f"Failed to download {obs_code} ({orientation}): {last_err}")


def parse_station_zip(zip_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Parse all monthly CSVs in a WDC XYZF zip onto the fixed 2022 1-min UTC grid.

    Returns (X, Y, H) float32 arrays of length N_MINUTES_YEAR (NaN for missing/sentinel)
    plus quality/header/acknowledgement metadata. Never interpolates or fills gaps.
    """
    x_arr = np.full(N_MINUTES_YEAR, np.nan, dtype=np.float32)
    y_arr = np.full(N_MINUTES_YEAR, np.nan, dtype=np.float32)
    h_arr = np.full(N_MINUTES_YEAR, np.nan, dtype=np.float32)

    ack_texts: List[str] = []
    data_qualities: set[str] = set()
    csv_files = 0
    raw_rows = 0
    sentinel_replaced = 0
    duplicate_timestamps = 0
    columns_seen: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".ack"):
                ack_texts.append(zf.read(name).decode("utf-8", errors="replace").strip())
                continue
            if not name.lower().endswith(".csv"):
                continue
            csv_files += 1
            raw_bytes = zf.read(name)
            # Extract header comments
            text_head = raw_bytes[:2000].decode("utf-8", errors="replace")
            for line in text_head.splitlines():
                if line.startswith("# Data Quality:"):
                    data_qualities.add(line.split(":", 1)[1].strip())
                elif not line.startswith("#"):
                    break

            df = pd.read_csv(io.BytesIO(raw_bytes), comment="#")
            columns_seen.add(",".join(df.columns))
            raw_rows += len(df)
            if "datetime" not in df.columns or "X" not in df.columns or "Y" not in df.columns:
                raise ValueError(f"Unexpected columns in {zip_path.name}/{name}: {list(df.columns)}")

            dt = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
            idx = ((dt - GRID_START).dt.total_seconds() // 60).to_numpy()
            valid_idx = np.isfinite(idx) & (idx >= 0) & (idx < N_MINUTES_YEAR)
            idx_int = idx[valid_idx].astype(np.int64)

            xv = pd.to_numeric(df["X"], errors="coerce").to_numpy(dtype=np.float64)[valid_idx]
            yv = pd.to_numeric(df["Y"], errors="coerce").to_numpy(dtype=np.float64)[valid_idx]

            # Replace WDC/IAGA missing sentinels (e.g., >=99990 or <=-99990) with NaN
            bad_x = ~np.isfinite(xv) | (np.abs(xv) >= MISSING_SENTINEL_THRESHOLD)
            bad_y = ~np.isfinite(yv) | (np.abs(yv) >= MISSING_SENTINEL_THRESHOLD)
            bad = bad_x | bad_y
            sentinel_replaced += int(np.sum((np.abs(xv) >= MISSING_SENTINEL_THRESHOLD) | (np.abs(yv) >= MISSING_SENTINEL_THRESHOLD)))

            xv[bad] = np.nan
            yv[bad] = np.nan
            hv = np.sqrt(xv * xv + yv * yv)

            # Check duplicate timestamps
            if len(idx_int) != len(np.unique(idx_int)):
                duplicate_timestamps += int(len(idx_int) - len(np.unique(idx_int)))

            x_arr[idx_int] = xv.astype(np.float32)
            y_arr[idx_int] = yv.astype(np.float32)
            h_arr[idx_int] = hv.astype(np.float32)

    n_valid = int(np.sum(np.isfinite(h_arr)))
    monthly_cov = {}
    month_starts = [
        int((pd.Timestamp(f"{STUDY_YEAR}-{m:02d}-01 00:00:00", tz="UTC") - GRID_START).total_seconds() // 60)
        for m in range(1, 13)
    ] + [N_MINUTES_YEAR]
    for m in range(1, 13):
        sl = h_arr[month_starts[m - 1] : month_starts[m]]
        monthly_cov[f"m{m:02d}_pct"] = round(100.0 * float(np.mean(np.isfinite(sl))), 3)

    info = {
        "csv_files": csv_files,
        "raw_rows": raw_rows,
        "valid_minutes": n_valid,
        "missing_minutes": N_MINUTES_YEAR - n_valid,
        "completeness_pct": round(100.0 * n_valid / N_MINUTES_YEAR, 4),
        "sentinel_replaced": sentinel_replaced,
        "duplicate_timestamps": duplicate_timestamps,
        "data_quality": "; ".join(sorted(data_qualities)),
        "columns_seen": "; ".join(sorted(columns_seen)),
        "h_median_nT": round(float(np.nanmedian(h_arr)), 2) if n_valid else np.nan,
        "h_std_nT": round(float(np.nanstd(h_arr)), 2) if n_valid else np.nan,
        "ack_text": "\n".join(ack_texts),
        **monthly_cov,
    }
    return x_arr, y_arr, h_arr, info


def verify_hdzf_vs_xyzf(xyzf_zip: Path, hdzf_zip: Path) -> Dict:
    """Verify H = sqrt(X^2 + Y^2) from XYZF matches WDC native/converted HDZF H."""
    _, _, h_from_xyz, _ = parse_station_zip(xyzf_zip)

    # Parse March 2022 HDZF
    h_direct = np.full(N_MINUTES_YEAR, np.nan, dtype=np.float64)
    with zipfile.ZipFile(hdzf_zip, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.lower().endswith(".csv"):
                continue
            df = pd.read_csv(io.BytesIO(zf.read(name)), comment="#")
            dt = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
            idx = ((dt - GRID_START).dt.total_seconds() // 60).to_numpy()
            ok = np.isfinite(idx) & (idx >= 0) & (idx < N_MINUTES_YEAR)
            hv = pd.to_numeric(df["H"], errors="coerce").to_numpy(dtype=np.float64)[ok]
            hv[np.abs(hv) >= MISSING_SENTINEL_THRESHOLD] = np.nan
            h_direct[idx[ok].astype(np.int64)] = hv

    both = np.isfinite(h_from_xyz) & np.isfinite(h_direct)
    diff = np.abs(h_from_xyz[both].astype(np.float64) - h_direct[both])
    dh_xyz = np.diff(h_from_xyz.astype(np.float64))
    dh_dir = np.diff(h_direct)
    both_dh = np.isfinite(dh_xyz) & np.isfinite(dh_dir)
    corr_dh = float(np.corrcoef(dh_xyz[both_dh], dh_dir[both_dh])[0, 1])

    return {
        "station": "ESK",
        "month": "2022-03",
        "n_compared_minutes": int(np.sum(both)),
        "max_abs_diff_H_nT": round(float(np.max(diff)), 6),
        "mean_abs_diff_H_nT": round(float(np.mean(diff)), 6),
        "p99_abs_diff_H_nT": round(float(np.percentile(diff, 99)), 6),
        "corr_delta_H": round(corr_dh, 10),
        "note": "WDC CSV rounds components to 0.1 nT, so sqrt(X^2+Y^2) vs H agrees within ~0.1 nT rounding precision.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--workers", type=int, default=MAX_DOWNLOAD_WORKERS)
    args = parser.parse_args()

    workers = min(max(1, args.workers), MAX_DOWNLOAD_WORKERS)
    work_root: Path = args.work_root
    raw_dir = work_root / "raw_wdc"
    meta_dir = work_root / "metadata"
    proc_dir = work_root / "processed"
    for d in (raw_dir, meta_dir, proc_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[01_download_wdc] Work root: {work_root} | stations: {len(STATION_CODES)} | workers: {workers}")
    obs_meta, geojson, av22 = ensure_metadata(meta_dir)

    # Index metadata & coordinates
    meta_by_code = {item["observatory_iaga_code"].upper(): item for item in obs_meta.get("data", [])}
    geo_by_code = {}
    for feat in geojson.get("features", []):
        props = feat.get("properties", {})
        c = (props.get("iaga_code") or "").upper()
        coords = feat.get("geometry", {}).get("coordinates", [None, None])
        if c:
            geo_by_code[c] = (coords[0], coords[1], props)

    # Record prompt candidate availability audit
    cand_audit = []
    for c in PROMPT_CANDIDATE_STATIONS:
        months_av = av22.get(c.lower(), {}).get(str(STUDY_YEAR), {}).get("months", [])
        cand_audit.append({
            "obs_code": c,
            "months_available_2022": ",".join(str(m) for m in months_av),
            "n_months_2022": len(months_av),
            "included_in_roster": c in STATION_CODES,
        })
    pd.DataFrame(cand_audit).to_csv(meta_dir / "prompt_candidate_availability_2022.csv", index=False)

    # Download all 24 stations (concurrency capped <= 3)
    t_start = time.time()
    manifest_rows: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {
            ex.submit(download_station_zip, code, raw_dir, STUDY_MONTHS, "XYZF"): code
            for code in STATION_CODES
        }
        for fut in concurrent.futures.as_completed(fut_map):
            code = fut_map[fut]
            res = fut.result()
            manifest_rows.append(res)
            print(
                f"  [{len(manifest_rows):02d}/{len(STATION_CODES)}] {code}: "
                f"{res['status']} ({res['bytes']/1e6:.2f} MB, {res['elapsed_s']:.1f}s)"
            )

    # Also download ESK March 2022 HDZF for H = sqrt(X^2+Y^2) cross-check
    hdzf_res = download_station_zip(
        "ESK", raw_dir, [3], orientation="HDZF", out_name="esk_2022_03_hdzf_verify.zip"
    )
    manifest_rows.append(hdzf_res)
    manifest_rows.sort(key=lambda r: (r["orientation"] != "XYZF", r["obs_code"]))
    pd.DataFrame(manifest_rows).to_csv(meta_dir / "download_manifest.csv", index=False)
    print(f"[01_download_wdc] Downloads complete in {time.time() - t_start:.1f}s")

    # Cross-check XYZF vs HDZF on ESK March 2022
    xcheck = verify_hdzf_vs_xyzf(raw_dir / "esk_2022_xyzf.zip", raw_dir / "esk_2022_03_hdzf_verify.zip")
    (meta_dir / "hdzf_xyzf_crosscheck.json").write_text(json.dumps(xcheck, indent=2), encoding="utf-8")
    print("[01_download_wdc] XYZF vs HDZF cross-check:", json.dumps(xcheck))

    # Parse all 24 stations onto common 525,600-minute UTC grid
    n_st = len(STATION_CODES)
    H_mat = np.full((N_MINUTES_YEAR, n_st), np.nan, dtype=np.float32)
    X_mat = np.full((N_MINUTES_YEAR, n_st), np.nan, dtype=np.float32)
    Y_mat = np.full((N_MINUTES_YEAR, n_st), np.nan, dtype=np.float32)

    station_rows = []
    quality_rows = []
    ack_blocks = []

    for j, code in enumerate(STATION_CODES):
        zpath = raw_dir / f"{code.lower()}_{STUDY_YEAR}_xyzf.zip"
        xv, yv, hv, info = parse_station_zip(zpath)
        X_mat[:, j] = xv
        Y_mat[:, j] = yv
        H_mat[:, j] = hv

        glat, glon, gprops = geo_by_code.get(code, (np.nan, np.nan, {}))
        d_mlat, d_mlon = compute_igrf13_dipole_coords(float(glat), float(glon))
        band = classify_dipole_band(d_mlat)

        m_item = meta_by_code.get(code, {})
        attrs = m_item.get("attributes", {})
        insts = "; ".join(gprops.get("institutes") or [])
        ack_attr = (attrs.get("acknowledgement") or "").replace("_x000D_", " ").replace("\r", " ").replace("\n", " ").strip()
        ack_zip = info.pop("ack_text")

        station_rows.append({
            "obs_code": code,
            "name": attrs.get("name") or gprops.get("name") or "",
            "geog_lat_deg": round(float(glat), 4),
            "geog_lon_deg": round(float(glon), 4),
            "igrf13_dipole_mlat_deg": round(d_mlat, 3),
            "igrf13_dipole_mlon_deg": round(d_mlon, 3),
            "lat_band": band,
            "institutes": insts,
            "acknowledgement_short": ack_attr,
            "in_prompt_list": code in PROMPT_CANDIDATE_STATIONS,
            "units": "nT",
            "data_quality": info["data_quality"],
            "completeness_2022_pct": info["completeness_pct"],
        })
        quality_rows.append({"obs_code": code, **info})
        ack_zip_clean = "\n".join(
            ln for ln in ack_zip.replace("_x000D_", " ").splitlines()
            if "@" not in ln and not re.search(r"(?i)\b(tel|phone|fax|e-?mail)\s*[:=]", ln)
        )
        ack_blocks.append(f"=== {code} ({attrs.get('name', '')}) ===\nInstitutes: {insts}\nAttribution: {ack_attr}\nWDC Ack (PII redacted):\n{ack_zip_clean or ack_attr}\n")
        print(
            f"  Parsed {code:4s} | geog=({glat:5.2f}, {glon:7.2f}) dipole_mlat={d_mlat:5.2f} "
            f"[{band}] | valid={info['completeness_pct']:6.2f}% | quality={info['data_quality']}"
        )

    pd.DataFrame(station_rows).to_csv(meta_dir / "station_metadata.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(meta_dir / "data_quality_summary.csv", index=False)
    (meta_dir / "acknowledgements.txt").write_text("\n".join(ack_blocks), encoding="utf-8")

    # Save compact compressed numpy bundle (~60 MB)
    npz_path = proc_dir / f"wdc_{STUDY_YEAR}_minute_H.npz"
    np.savez_compressed(
        npz_path,
        station_codes=np.array(STATION_CODES),
        start_utc=np.array(GRID_START.isoformat()),
        H=H_mat,
        X=X_mat,
        Y=Y_mat,
    )
    print(f"[01_download_wdc] Saved {npz_path} ({npz_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
