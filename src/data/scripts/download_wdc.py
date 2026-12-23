#!/usr/bin/env python3
"""Download WDC Edinburgh hourly geomagnetic observatory data (2012-2024) for selected stations.

Reads:
  - selected_stations.json

Saves:
  - raw/wdc/zips/{CODE}_2012_2024.zip (or split chunks if HTTP 413)
  - raw/wdc/qd_coords_2018.geojson
  - raw/wdc/annual_means_discontinuities.json
  - raw/wdc/manifest.json (URLs, SHA256, byte sizes, download timestamps)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import requests

DATA_DIR = Path(__file__).resolve().parent.parent
RAW_WDC_DIR = DATA_DIR / "raw" / "wdc"
ZIPS_DIR = RAW_WDC_DIR / "zips"
WDC_ZIP_BASE = "https://wdcapi.bgs.ac.uk/data/zipped-data/hour"
MAX_WORKERS = 6


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_zip(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def download_zip(url: str, dest: Path, retries: int = 4, timeout: int = 180) -> int:
    """Download a zip file atomically. Returns HTTP status code (413 returned without raising)."""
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
                if resp.status_code == 413:
                    return 413
                if resp.status_code == 404:
                    return 404
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            if not is_valid_zip(tmp):
                raise RuntimeError(f"Downloaded file from {url} is not a valid ZIP")
            os.replace(tmp, dest)
            return 200
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            time.sleep(min(3 * attempt, 15))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def download_station(code: str) -> list[dict]:
    """Download 2012-2024 hourly CSV (orientation=original) for a single station."""
    code_u = code.upper()
    code_l = code.lower()

    full_dest = ZIPS_DIR / f"{code_u}_2012_2024.zip"
    full_url = f"{WDC_ZIP_BASE}/{code_l}?start_dt=2012-01-01&end_dt=2025-01-01&file_format=csv&orientation=original"

    if is_valid_zip(full_dest):
        return [{
            "code": code_u,
            "period": "2012-2024",
            "filename": full_dest.name,
            "relative_path": str(full_dest.relative_to(DATA_DIR)),
            "url": full_url,
            "bytes": full_dest.stat().st_size,
            "sha256": sha256_file(full_dest),
            "downloaded_utc": dt.datetime.fromtimestamp(full_dest.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
            "status": "cached",
        }]

    status = download_zip(full_url, full_dest)
    if status == 200:
        return [{
            "code": code_u,
            "period": "2012-2024",
            "filename": full_dest.name,
            "relative_path": str(full_dest.relative_to(DATA_DIR)),
            "url": full_url,
            "bytes": full_dest.stat().st_size,
            "sha256": sha256_file(full_dest),
            "downloaded_utc": dt.datetime.fromtimestamp(full_dest.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
            "status": "downloaded",
        }]

    # Fallback: split into two half-ranges if 413 Request Entity Too Large
    if status == 413:
        records = []
        for label, s_dt, e_dt in [
            ("2012-2018", "2012-01-01", "2019-01-01"),
            ("2019-2024", "2019-01-01", "2025-01-01"),
        ]:
            part_dest = ZIPS_DIR / f"{code_u}_{label.replace('-', '_')}.zip"
            part_url = f"{WDC_ZIP_BASE}/{code_l}?start_dt={s_dt}&end_dt={e_dt}&file_format=csv&orientation=original"
            if not is_valid_zip(part_dest):
                p_stat = download_zip(part_url, part_dest)
                if p_stat != 200:
                    raise RuntimeError(f"Chunk download failed for {code_u} {label}: HTTP {p_stat}")
            records.append({
                "code": code_u,
                "period": label,
                "filename": part_dest.name,
                "relative_path": str(part_dest.relative_to(DATA_DIR)),
                "url": part_url,
                "bytes": part_dest.stat().st_size,
                "sha256": sha256_file(part_dest),
                "downloaded_utc": dt.datetime.fromtimestamp(part_dest.stat().st_mtime, tz=dt.timezone.utc).isoformat(),
                "status": "downloaded_split",
            })
        return records

    raise RuntimeError(f"Unexpected HTTP {status} for {code_u}: {full_url}")


def download_aux_metadata(codes: list[str]) -> list[dict]:
    aux = []
    # 1. Quasi-dipole coordinates (2018-01-01 mid-epoch) for audit cross-check
    qd_url = f"https://wdcapi.bgs.ac.uk/metadata/wdc-geojson-qd-coords?iaga-codes={','.join(c.lower() for c in codes)}&datetime=2018-01-01T00:00:00"
    qd_dest = RAW_WDC_DIR / "qd_coords_2018.geojson"
    # 2. Annual means discontinuities catalogue
    disc_url = "https://wdcapi.bgs.ac.uk/data/annual-means-discontinuities"
    disc_dest = RAW_WDC_DIR / "annual_means_discontinuities.json"

    for name, url, dest in [
        ("qd_coords_2018", qd_url, qd_dest),
        ("annual_means_discontinuities", disc_url, disc_dest),
    ]:
        if not dest.exists() or dest.stat().st_size == 0:
            try:
                resp = requests.get(url, headers={"User-Agent": "geomag-study-downloader/1.0"}, timeout=120)
                resp.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(resp.content)
                os.replace(tmp, dest)
            except Exception as exc:
                print(f"Warning: auxiliary fetch {name} failed: {exc}", flush=True)
                continue
        aux.append({
            "name": name,
            "relative_path": str(dest.relative_to(DATA_DIR)),
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        })
    return aux


def main() -> None:
    sel = json.loads((DATA_DIR / "selected_stations.json").read_text(encoding="utf-8"))
    codes: list[str] = sel["codes"]
    ZIPS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading WDC Edinburgh hourly CSV zips (orientation=original) for {len(codes)} stations ({MAX_WORKERS} workers)...", flush=True)
    all_records: list[dict] = []
    done = 0
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(download_station, code): code for code in codes}
        for fut in as_completed(futs):
            code = futs[fut]
            recs = fut.result()
            all_records.extend(recs)
            done += 1
            b = sum(r["bytes"] for r in recs)
            total_bytes += b
            print(f"  [{done:2d}/{len(codes)}] {code}: {b/1024:.1f} KB ({recs[0]['status']})", flush=True)

    all_records.sort(key=lambda r: (r["code"], r["period"]))
    aux_records = download_aux_metadata(codes)

    # Also hash core metadata/availability files
    core_files = []
    for fname, url in [
        ("observatory_metadata.json", "https://wdcapi.bgs.ac.uk/metadata/observatory-metadata?historical_instruments=false"),
        ("availability_hour_2012_2024.json", "https://wdcapi.bgs.ac.uk/data/data-availability/hour?start_dt=2012-01-01&end_dt=2025-01-01&formatting=simple-json"),
        ("openapi.json", "https://wdcapi.bgs.ac.uk/openapi.json"),
        ("usage.html", "https://wdc.bgs.ac.uk/usage"),
        ("how-to-guide.html", "https://wdc.bgs.ac.uk/how-to-guide"),
    ]:
        p = RAW_WDC_DIR / fname
        if p.exists():
            core_files.append({
                "filename": fname,
                "relative_path": str(p.relative_to(DATA_DIR)),
                "url": url,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })

    manifest = {
        "source": "World Data Centre for Geomagnetism (Edinburgh), British Geological Survey",
        "usage_policy_url": "https://wdc.bgs.ac.uk/usage",
        "total_station_zip_bytes": total_bytes,
        "core_files": core_files,
        "auxiliary_files": aux_records,
        "station_zips": all_records,
    }
    (RAW_WDC_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done! Total WDC zip size: {total_bytes / 1e6:.2f} MB across {len(all_records)} zip files.", flush=True)


if __name__ == "__main__":
    main()
