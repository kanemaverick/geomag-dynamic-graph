"""Single-connection BAS v2 / NASA SPDF acquisition and file verification."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import zlib

RAW, OUT, LOG = Path("raw"), Path("processed"), Path("audit")
YEARS = range(1997, 2009)
BAS = "https://ramadda.data.bas.ac.uk/repository/entry/get/Shore-ds07.nc.gz?entryid=synth:4013dcb3-5151-44ae-9bae-885943139600:L1Nob3JlLWRzMDcubmMuZ3o="
GZ = RAW / "Shore-ds07.nc.gz"
NC = GZ.with_suffix("")
N_GZ, N_NC = 2_319_910_392, 12_459_419_743
OMNI = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
CHUNK = 4 * 1024**2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for b in iter(lambda: src.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def save_report(name, data):
    LOG.mkdir(exist_ok=True)
    (LOG / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def manifest(path, url):
    s = path.stat()
    return dict(file=path.name, bytes=s.st_size, url=url, sha256=sha(path),
                local_mtime_utc=datetime.fromtimestamp(s.st_mtime, timezone.utc).isoformat())


def curl(url, dest, resume=False):
    args = ["curl.exe" if shutil.which("curl.exe") else "curl",
            "--fail", "--location", "--show-error", "--silent",
            "--speed-limit", "2048", "--speed-time", "100", "--connect-timeout", "20"]
    args += ["--continue-at", "-"] if resume else ["--max-time", "150", "--retry", "1", "--retry-delay", "5"]
    subprocess.run(args + ["--output", str(dest), url], check=True)


def verify_bas(allow_fetch):
    RAW.mkdir(exist_ok=True)
    if allow_fetch and (not GZ.exists() or GZ.stat().st_size < N_GZ):
        curl(BAS, GZ, resume=True)
    require(GZ.stat().st_size == N_GZ, "BAS gzip size mismatch")
    with gzip.open(GZ, "rb") as src:
        header = src.read(48)
        require(header[:8] == b"\x89HDF\r\n\x1a\n" and int.from_bytes(header[28:36], "little") == N_NC,
                "HDF5 superblock mismatch")
    bas = manifest(GZ, BAS)
    print("BAS gzip", bas["sha256"], flush=True)
    with GZ.open("rb") as src:
        src.seek(-8, 2)
        expected_crc, isize = struct.unpack("<II", src.read(8))
    tmp = NC.with_suffix(".nc.partial")
    require(shutil.disk_usage(RAW).free > N_NC + 3_000_000_000, "insufficient disk space")
    nc_digest, crc, size = hashlib.sha256(), 0, 0
    try:
        # Read through EOF for gzip's own CRC32 and ISIZE checks as well.
        with gzip.open(GZ, "rb") as src, tmp.open("wb") as dst:
            for block in iter(lambda: src.read(CHUNK), b""):
                size += len(block)
                require(size <= N_NC, "oversize NetCDF")
                crc = zlib.crc32(block, crc)
                nc_digest.update(block)
                dst.write(block)
        require(size == N_NC and size % 2**32 == isize and crc == expected_crc, "CRC/ISIZE mismatch")
        if NC.exists():
            require(sha(NC) == nc_digest.hexdigest(), "existing NetCDF differs")
        else:
            tmp.replace(NC)
    finally:
        tmp.unlink(missing_ok=True)
    bas.update(nc_bytes=size, nc_sha256=nc_digest.hexdigest(), crc32=f"{crc:08x}",
               gzip_trailer_crc32=f"{expected_crc:08x}", isize=isize, crc_and_isize_ok=True)
    save_report("bas_source.json", bas)
    print("NetCDF", bas["nc_sha256"], "CRC32", bas["crc32"], "ISIZE", isize, flush=True)


def get_omni():
    dest = RAW / "omni"
    dest.mkdir(parents=True, exist_ok=True)
    files = []
    for name in ["omni2.text"] + [f"omni2_{y}.dat" for y in YEARS]:
        path = dest / name
        url = OMNI + "/" + name
        if not path.exists():
            partial = path.with_suffix(".partial")
            curl(url, partial)
            if name.endswith(".dat"):
                require(partial.stat().st_size > 2_800_000, "incomplete OMNI file")
            partial.replace(path)
        files.append(manifest(path, url))
        print(name, files[-1]["bytes"], files[-1]["sha256"], flush=True)
    save_report("omni_sources.json", files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["all", "verify", "omni"], default="all", nargs="?")
    stage = parser.parse_args().stage
    if stage != "omni":
        verify_bas(allow_fetch=stage == "all")
    if stage != "verify":
        get_omni()
