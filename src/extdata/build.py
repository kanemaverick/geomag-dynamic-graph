"""Build the 2025 archive. Fail closed on unexpected HTTP responses, timeline or schema."""
import argparse
import calendar
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import fetch
from freeze import KEYS, STATIC, modules, require

HERE = Path(__file__).resolve().parent
REF_SHA = "6e7bbc0599c939b6c85c9a21b99e73aa286b9d9548eab9307188684d25285214"
GRID = np.arange("2025-01-01", "2026-01-01", dtype="datetime64[h]")
T = len(GRID)


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dump(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def reference():
    data = (HERE/"reference.json").read_bytes()
    require(fetch.sha(data) == REF_SHA, "frozen reference changed")
    return json.loads(data)


def kyoto(raw):
    vals, versions = [], Counter()
    for m in range(1, 13):
        lines = [line for line in (raw/f"dst25{m:02}.txt").read_text(encoding="ascii").splitlines()
                 if line.startswith("DST")]
        require(len(lines) == calendar.monthrange(2025, m)[1], f"Kyoto day count {m}")
        for d, line in enumerate(lines, start=1):
            require(len(line) == 120 and line.startswith(f"DST25{m:02}*{d:02}") and line[14:16] == "20",
                    "Kyoto date or format")
            versions[line[10:14]] += 1
            base = int(line[16:20]) * 100
            for i in range(20, 116, 4):
                val = int(line[i:i+4])
                vals.append(np.nan if val == 9999 else val + base)
    return np.array(vals, dtype=np.float64), dict(versions)


def apply_qc(b, mag_lat, ref, qc):
    f = np.sqrt(np.sum(b**2, axis=1))
    finite = np.isfinite(b).all(axis=1)
    q1 = finite & ((f < qc.F_MIN_NT) | (f > qc.F_MAX_NT))
    lim = qc.DEV_THRESH_HIGHLAT_NT if abs(mag_lat) >= qc.HIGHLAT_MLAT_DEG else qc.DEV_THRESH_MIDLOW_NT
    dev = np.maximum(abs(f - ref["f_nT"]), np.max(abs(b - ref["xyz_nT"]), axis=1))
    q2 = finite & ~q1 & (dev > lim)
    clean = b.copy()
    clean[q1 | q2] = np.nan
    return clean, q1, q2, lim, dev


def parse_one(code, paths, wdc):
    b, meta = wdc.parse_station_zips(code, paths, int(GRID[0].astype("int64")), T)
    del meta["ack_text"], meta["data_usage_headers"]
    ts = meta["timestamp_stats"]
    require(not (ts["unparseable"] or ts["out_of_range"] or ts["other_minute"]
                 or meta["duplicate_exact"] or meta["duplicate_conflict"]), f"{code} timestamps")
    return b, meta


def arrays_meta(a):
    return [dict(name=k, shape="x".join(map(str, a[k].shape)), dtype=a[k].dtype.str,
                 bytes=a[k].nbytes, sha256=hashlib.sha256(a[k].tobytes(order="C")).hexdigest())
            for k in KEYS]


def build(work, data):
    ref = reference()
    wdc, qc, omni = modules(data)
    raw = work/"raw"
    receipts = {k: fetch.cached(raw, k, u) for k, u in fetch.urls(ref["codes"]).items()}
    inv = json.loads((raw/"availability.json").read_text())
    stations = {k: np.asarray(ref[k], dtype="<U3" if k == "codes" else "<f8") for k in STATIC}
    o = omni.parse_omni_year(raw/"omni2_2025.dat", 2025)
    require(np.array_equal(o["time"], GRID), "OMNI grid")
    kd, versions = kyoto(raw)
    discrepancies = np.flatnonzero(~np.isclose(kd, o["dst"], atol=0, rtol=0, equal_nan=True))
    print("Kyoto version counts", versions, "Dst mismatch", len(discrepancies))
    require(versions == {"PPX1": 365}, "Kyoto snapshot changed")
    require(len(discrepancies) == 0, "Review Kyoto vs OMNI snapshot before releasing")
    B = np.full((T, 68, 3), np.nan)
    ledger = {}
    for i, code in enumerate(ref["codes"]):
        receipt = receipts[code+".zip"]
        paths = [raw/receipt["file"]] if receipt["kind"] == "csv_zip" else []
        months = inv[code.lower()]["2025"]["months"]
        actual_months, numeric_hash = [], hashlib.sha256()
        for path in paths:
            with ZipFile(path) as z:
                for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
                    month = int(name[-6:-4])
                    require(name == f"{code.lower()}2025-{month:02}.csv", name)
                    actual_months.append(month)
                    lines = z.read(name).splitlines()
                    require(lines[0].decode().strip() == f"# Observatory Code: {code}", "station mismatch")
                    for line in lines:
                        if not line.startswith(b"#"):
                            numeric_hash.update(line+b"\n")
        require(sorted(months) == sorted(actual_months), f"inventory mismatch {code}")
        b, meta = parse_one(code, paths, wdc)
        clean, q1, q2, lim, dev = apply_qc(b, ref["mlat"][i], ref["train_reference"][code], qc)
        B[:, i, :] = clean
        ledger[code] = dict(http=receipt["http"], inventory_months=months, csv_months=actual_months,
            csv_no_comments_sha256=numeric_hash.hexdigest() if paths else None, **meta,
            pre_qc_full=int(np.isfinite(b).all(axis=1).sum()),
            pre_qc_partial=int((np.isfinite(b).any(axis=1) & ~np.isfinite(b).all(axis=1)).sum()),
            threshold_nT=lim, qc1=int(q1.sum()), qc2=int(q2.sum()),
            qc1_runs=qc.contiguous_runs(np.flatnonzero(q1), GRID),
            qc2_runs=qc.contiguous_runs(np.flatnonzero(q2), GRID),
            max_deviation_after_qc1_nT=float(np.nanmax(dev[~q1])) if np.isfinite(dev[~q1]).any() else None,
            valid_xyz=int(np.isfinite(clean).all(axis=1).sum()))
    sources = {**stations, **o, "B": B}
    a = {k: sources[k] for k in KEYS}
    path = work/"hourly_2025.npz"
    require(not path.exists(), "output exists, use a fresh work directory")
    wdc.save_npz_atomic(path, **a)
    with np.load(path, allow_pickle=False) as z:
        require(tuple(z.files) == KEYS and arrays_meta(z) == arrays_meta(a), "archive reload")
    reports = work/"reports"
    reports.mkdir(exist_ok=True)
    write_csv(reports/"provenance.csv", list(receipts.values()))
    write_csv(reports/"arrays.csv", arrays_meta(a))
    dump(reports/"qc.json", ledger)
    digest = wdc.sha256_file(path)
    (reports/"archive.sha256").write_text(f"{digest}  hourly_2025.npz\n")
    print(path.name, path.stat().st_size, digest)
    print("Counts", {k: sum(r[k] for r in ledger.values()) for k in ("pre_qc_full","pre_qc_partial","qc1","qc2","valid_xyz")})
    print("Stations", [c for c, r in ledger.items() if r["valid_xyz"]])
    print("Missing", {k: np.isnan(v).sum().item() for k, v in o.items() if k != "time"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=Path.cwd())
    ap.add_argument("--data", type=Path, default=HERE.parent/"data")
    args = ap.parse_args()
    build(args.work, args.data)
