"""One HTTPS request at a time. Only public WDC Kyoto HAPI endpoints."""
from __future__ import annotations

import calendar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path("aecheck")
RAW, OUT = ROOT / "best", ROOT / "audit"
HAPI = "https://wdc.kugi.kyoto-u.ac.jp/hapi"
ORDER = (2006, 2007, 2008, *range(1997, 2006))
DATASET = "min_ae"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024*1024), b""):
            h.update(buf)
    return h.hexdigest()


def expected(year):
    return (365 + calendar.isleap(year))*24


def get(name, route, year=None):
    path = RAW / name
    info = RAW / (name+".json")
    url = HAPI + route
    if path.is_file() and info.is_file():
        item = json.loads(info.read_text())
        require(item["url"] == url and item["sha256"] == sha(path), name + " cache conflict")
        return item
    # No cookie, credentials, challenge handling or automatic retries.
    tmp = path.with_suffix(".partial")
    args = ["curl.exe" if os.name=="nt" else "curl", "--silent", "--show-error",
            "--fail", "--proto", "=https", "--connect-timeout", "20", "--max-time", "240",
            "--limit-rate", "1500K", "--max-filesize", "18000000", "--output", str(tmp),
            "--write-out", "%{response_code} %{content_type}", url]
    started = datetime.now(timezone.utc).isoformat()
    codes_only=name.endswith(".csv")
    if codes_only:
        args.insert(1,"--compressed")
    p = subprocess.run(args, capture_output=True, text=True)
    require(p.returncode==0 and p.stdout.startswith("200 "), f"stop {name} {p.stdout} {p.stderr}")
    with tmp.open("rb") as f:
        header = f.read(1024)
    require(b"<html" not in header.lower() and b"captcha" not in header.lower(), "stop unexpected web page")
    if codes_only:
        require(header.startswith(str(year).encode()+b"-01-01T00:00:00"),"stop unexpected CSV")
        with tmp.open("rb") as f:
            require(sum(1 for row in f)==expected(year)*60,"incomplete minute code series")
    elif year:
        require(header.startswith(b"AEALAOAU    "), "stop unexpected WDC response")
        n = 0
        with tmp.open("rb") as f:
            for row in f:
                line=row.rstrip(b"\r\n")
                require(len(line)==400 and line[:12]==b"AEALAOAU    ", "bad 400-byte record")
                require(line[24:34].strip()==b"PRVAE/E02", f"{name} edition change, review needed")
                n += 1
        require(n==4*expected(year), f"{name} {n} rows, unexpected size")
    else:
        metadata=json.loads(tmp.read_bytes())
        require(metadata["status"]["code"]==1200, "metadata unavailable")
    saved=dict(name=name, url=url, started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
               response=p.stdout, bytes=tmp.stat().st_size, sha256=sha(tmp))
    tmp.replace(path)
    info.write_text(json.dumps(saved, indent=2)+"\n")
    print(name,saved["bytes"],saved["sha256"],flush=True)
    time.sleep(4)
    return saved


def main():
    RAW.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True)
    files=[]
    for year in ORDER:
        query=(f"/data?id={DATASET}&time.min={year}-01-01T00:00:00Z"
               f"&time.max={year+1}-01-01T00:00:00Z&format=wdc")
        files.append(get(f"kyoto_{year}.wdc",query,year))
        (OUT/"kyoto_sources.json").write_text(json.dumps(files,indent=2)+"\n")
    for kind in ("hour_ae", DATASET, "min_ae_final"):
        files.append(get(kind+".info", "/info?id="+kind))
    (OUT/"kyoto_sources.json").write_text(json.dumps(files,indent=2)+"\n")


if __name__=="__main__":
    main()
