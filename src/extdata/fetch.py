"""Fetch 2025 public files with at most 3 concurrent GETs. No account required."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile
import requests

WDC = "https://wdcapi.bgs.ac.uk/data"
RANGE = "start_dt=2025-01-01&end_dt=2026-01-01"
NASA = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
KYOTO = "https://wdc.kugi.kyoto-u.ac.jp/dst_provisional"
HERE = Path(__file__).resolve().parent


def urls(codes):
    base = {
        "availability.json": f"{WDC}/data-availability/hour?{RANGE}",
        "omni2_2025.dat": f"{NASA}/omni2_2025.dat",
        "ow_data.html": "https://omniweb.gsfc.nasa.gov/html/ow_data.html",
        "omni2.text": f"{NASA}/omni2.text",
    }
    for code in codes:
        base[f"{code}.zip"] = (f"{WDC}/zipped-data/hour/{code.lower()}?{RANGE}"
                                 "&file_format=csv&orientation=original")
    for i in range(1, 13):
        base[f"dst25{i:02}.txt"] = f"{KYOTO}/2025{i:02}/dst25{i:02}.for.request"
    # Same 2025 network only. Supplemental checks never feed the output arrays.
    for code in ["CBI", "LRV"]:
        base[f"xyz_{code}.zip"] = base[f"{code}.zip"].replace("=original", "=XYZF")
    check_codes = "cbi,cki,clf,cnb,eyr,gng,hua,kdu,kny,lrv,mcq,mmb,sbl,tdc,tsu"
    base["minute_check.zip"] = (f"{WDC}/zipped-data/minute/{check_codes}?"
                                "start_dt=2025-01-01&end_dt=2025-01-02&file_format=csv&orientation=XYZF")
    for m in range(1, 13):
        base[f"minute_{m:02}.zip"] = (f"{WDC}/zipped-data/minute/{check_codes}?"
            f"start_dt=2025-{m:02}-12&end_dt=2025-{m:02}-13&file_format=csv&orientation=XYZF")
    return base


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate(key, status, content):
    if key.endswith(".zip"):
        if status == 202:
            if json.loads(content)["detail"][0]["type"] == "No data for criteria.":
                return "no_data"
        if status == 200:
            with ZipFile(io.BytesIO(content)) as z:
                if any(n.endswith(".csv") for n in z.namelist()) and z.testzip() is None:
                    return "csv_zip"
    elif status == 200:
        if key == "availability.json" and isinstance(json.loads(content), dict):
            return "inventory"
        if key.startswith("dst") and content.startswith(b"DST25"):
            return "kyoto_month"
        if key.endswith(".dat") and len(content.splitlines()) == 8760:
            return "omni_year"
        if key in ("ow_data.html", "omni2.text") and b"Dst" in content:
            return "documentation"
    raise ValueError(f"unexpected response for {key}, HTTP {status}, {len(content)} bytes")


def cached(raw, key, url):
    receipt = raw / (key + ".json")
    r = json.loads(receipt.read_text())
    data = (raw / r["file"]).read_bytes()
    if (r["url"] != url or sha(data) != r["sha256"]
            or validate(key, r["http"], data) != r["kind"]):
        raise ValueError(f"inconsistent cache: {key}")
    return r


def get(raw, key, url):
    receipt = raw / (key + ".json")
    if receipt.exists():
        return cached(raw, key, url)
    failures = []
    with requests.Session() as client:
        client.trust_env = False
        client.headers["User-Agent"] = "geomag-study-downloader/1.0"
        for k in range(4):
            try:
                resp = client.get(url, timeout=(15, 100))
                data = resp.content
                kind = validate(key, resp.status_code, data)
                file = key if kind != "no_data" else key[:-4] + ".empty.json"
                r = dict(file=file, url=url, http=resp.status_code, kind=kind,
                         bytes=len(data), sha256=sha(data),
                         utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         last_modified=resp.headers.get("Last-Modified", ""),
                         retries="|".join(failures))
                (raw / file).write_bytes(data)
                receipt.write_text(json.dumps(r, indent=2) + "\n")
                print(key, kind, len(data), flush=True)
                return r
            except (requests.RequestException, ValueError, KeyError, IndexError) as e:
                failures.append(type(e).__name__)
                if k == 3:
                    raise
                time.sleep(2**(k+1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path.cwd())
    parser.add_argument("--stations", type=Path, default=HERE / "reference.json")
    args = parser.parse_args()
    codes = json.loads(args.stations.read_text())["codes"]
    if len(codes) != len(set(codes)) or len(codes) != 68:
        raise ValueError("Use the fixed 68 stations")
    raw = args.work / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(get, raw, key, url) for key, url in urls(codes).items()]
        print("Verified receipts", len([job.result() for job in jobs]))


if __name__ == "__main__":
    main()
