"""Reconstruct station-hour series from pre-EOF bins, then align to OMNI2."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import netCDF4 as nc

from bas import (MONTHS, AE_CODES, DST_CODES, N_BINS, MIN_COUNT, SPLITS,
                 check_schema, process_month, select, coords)
from sources import LOG, NC, OUT, YEARS, require, sha, save_report
from omni import load_omni, FIELDS

UTC = np.arange("1997-01-01T00", "2009-01-01T00", dtype="datetime64[h]")
CACHE = OUT / "bas_only.npz"
FINAL = OUT / "polar.npz"


def write_csv(name, rows):
    with (LOG / name).open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def save_atomic(path, arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    with np.load(tmp, allow_pickle=False) as test:
        require(set(test.files) == set(arrays), "reload keys")
        for k, v in arrays.items():
            x = test[k]
            require(x.dtype == v.dtype and np.array_equal(v, x, equal_nan=v.dtype.kind == "f"),
                    "reload mismatch " + k)
    tmp.replace(path)
    print(path.name, sha(path), flush=True)


def summarize_stations(annual, chosen, static, votes):
    all_codes = sorted(set().union(*(set(row) for row in annual.values())))
    train = sum((annual[y] for y in SPLITS["train"]), Counter())
    require(chosen == select(train), "recomputed train rank")
    rows = []
    for s in all_codes:
        reason = ("AE" if s in AE_CODES else "Dst" if s in DST_CODES else
                  "no_training_hours" if not train[s] else "rank" if s not in chosen else "selected")
        row = dict(code=s, status=reason, rank=chosen.index(s)+1 if s in chosen else "",
                   train_slots=int(votes[s].sum()))
        for label, years in SPLITS.items():
            row[label+"_hours"] = sum(annual[y][s] for y in years)
        row.update({str(y): annual[y][s] for y in YEARS})
        row.update({k: float(v[chosen.index(s)]) if s in chosen else "" for k, v in static.items()})
        rows.append(row)
    write_csv("station_coverage.csv", rows)
    print("Excluded AE", sorted(set(all_codes) & AE_CODES), "Dst", sorted(set(all_codes) & DST_CODES))
    print("Selected", " ".join(chosen), flush=True)
    return dict(distinct_contributors=len(all_codes),
                training_candidates=sum(h>0 and s not in AE_CODES | DST_CODES for s, h in train.items()),
                observed_ae_codes=sorted(AE_CODES.intersection(all_codes)),
                observed_dst_codes=sorted(DST_CODES.intersection(all_codes)),
                selected=len(chosen), min_train_hours=train[chosen[-1]], max_train_hours=train[chosen[0]])


def build_bas():
    digest = json.loads((LOG / "bas_source.json").read_text())
    require(NC.stat().st_size == digest["nc_bytes"] and sha(NC) == digest["nc_sha256"], "BAS checksum")
    OUT.mkdir(exist_ok=True)
    nc.set_chunk_cache(2*1024**2, 107, 0.75)
    grid = np.full((2, N_BINS), np.nan)
    votes = defaultdict(lambda: np.zeros(N_BINS, np.int64))
    angles = defaultdict(complex)
    annual = {y: Counter() for y in YEARS}
    monthly, prev = [], None
    with TemporaryDirectory(dir=OUT) as cache:
        with nc.Dataset(NC, "r") as ds:
            check_schema(ds)
            for ym in MONTHS:
                data, stats, prev = process_month(ds, ym, grid, votes, angles, prev)
                monthly.append(stats)
                counts = data["count"]
                annual[int(ym[:4])].update({str(s): int(n) for s, n, any_obs in
                    zip(data["code"], (counts >= MIN_COUNT).sum(0), counts.any(0)) if any_obs})
                np.savez(Path(cache) / (ym+".npz"), **data)
                if ym == "200412":
                    train = sum((annual[y] for y in SPLITS["train"]), Counter())
                    chosen = select(train)
                    static = coords(votes, angles, grid, chosen)
                    print("Frozen at 200412", len(chosen), "stations", train[chosen[-1]], "cutoff", flush=True)
                if ym.endswith("12") or ym == MONTHS[0]:
                    print(ym, stats["stations_month"], "codes", stats["month_rows"], "rows",
                          stats["invalid_triplets"], "invalid", flush=True)
        write_csv("bas_monthly.csv", monthly)
        summary = summarize_stations(annual, chosen, static, votes)
        shape = (len(UTC), len(chosen))
        arrays = dict(time=UTC, code=np.asarray(chosen), codes=np.asarray(chosen),
                      B=np.full((*shape, 3), np.nan), count=np.zeros(shape, np.uint8),
                      mlt=np.full(shape, np.nan), **static)
        i = 0
        for ym in MONTHS:
            with np.load(Path(cache) / (ym+".npz"), allow_pickle=False) as data:
                left, right = np.intersect1d(chosen, data["code"], return_indices=True)[1:]
                j = i + len(data["count"])
                require(str(UTC[i].astype("datetime64[M]")).replace("-", "") == ym, "month join")
                for k in ("B", "count", "mlt"):
                    arrays[k][i:j, left] = data[k][:, right]
                i = j
        require(i == len(UTC), "incomplete time dimension")
    for s, col in zip(chosen, arrays["count"].T):
        train_count = col[UTC < np.datetime64("2005")]
        require(int(train_count[train_count >= MIN_COUNT].sum()) == int(votes[s].sum()), "training vote mismatch")
        require(sum(annual[y][s] for y in YEARS) == int((col >= MIN_COUNT).sum()), "coverage mismatch")
    for k in ["padded_rows", "prior_rows", "following_rows", "month_rows", "invalid_triplets",
              "padded_invalid", "distinct_slots", "duplicated_station_slots", "duplicated_bin_slots", "bad_timestamps"]:
        summary[k] = sum(int(m[k]) for m in monthly)
    distinct = np.unique(grid[:, np.isfinite(grid[0])], axis=1)
    require(distinct.shape[1] == np.isfinite(grid[0]).sum(), "duplicate grid coordinates")
    summary.update(unequal_adjacent_overlaps=sum(m["prev_overlap_equal"] is False for m in monthly),
                   distinct_spatial_bins=int(distinct.shape[1]), colat_range_deg=[float(x) for x in
                   (np.nanmin(grid[0]), np.nanmax(grid[0]))], longitude_range_deg=[float(x) for x in
                   (np.nanmin(grid[1]), np.nanmax(grid[1]))])
    save_report("bas_check.json", summary)
    save_atomic(CACHE, arrays)
    return arrays


def quality(arrays):
    t, count, B, mlt = [arrays[k] for k in ("time", "count", "B", "mlt")]
    require(np.array_equal(UTC, t), "not hourly")
    require(not set(arrays["code"]).intersection(AE_CODES | DST_CODES), "excluded station present")
    valid = count >= MIN_COUNT
    require(count.max() <= 12 and np.isfinite(B[valid]).all() and np.isnan(B[~valid]).all(), "B mask")
    require(np.all((0 <= mlt[valid]) & (mlt[valid] < 24)) and np.isnan(mlt[~valid]).all(), "MLT mask")
    for k in FIELDS:
        require(arrays[k].shape == t.shape and not np.any(np.isinf(arrays[k])), "OMNI field " + k)
    year = t.astype("datetime64[Y]").astype(int) + 1970
    periods = {**SPLITS, **{str(y): [y] for y in YEARS}}
    rows = []
    for p, years in periods.items():
        mask = np.isin(year, list(years))
        v = valid[mask]
        n = v.sum(1)
        coverage = np.mean(v, axis=0)
        row = dict(period=p, hours=len(n), station_hours=int(v.sum()), coverage=v.mean(),
                   min_station=coverage.min(), median_station=np.median(coverage), max_station=coverage.max(),
                   stations_ever=(coverage > 0).sum(), min_active=n.min(), median_active=np.median(n),
                   mean_active=n.mean(), max_active=n.max(), zero_active=(n==0).sum(),
                   omni8_complete=np.isfinite(np.stack([arrays[k][mask] for k in FIELDS])).all(0).sum())
        row.update({f"slots_{j}": int((count[mask] == j).sum()) for j in range(13)})
        rows.append(row)
    write_csv("split_coverage.csv", rows)
    for x in rows[:3]:
        print(x["period"], x["hours"], x["coverage"], x["mean_active"], "mean active", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["all", "bas", "join"], default="all", nargs="?")
    stage = parser.parse_args().stage
    start = time.monotonic()
    print(datetime.now(timezone.utc).isoformat(), stage, "Python", platform.python_version(),
          "numpy", np.__version__, "netCDF4", nc.__version__, flush=True)
    if stage != "join":
        arrays = build_bas()
    else:
        with np.load(CACHE, allow_pickle=False) as src:
            arrays = {k: src[k] for k in src.files}
    if stage != "bas":
        arrays.update(load_omni())
        quality(arrays)
        save_atomic(FINAL, arrays)
        save_report("interface.json", dict(sha256=sha(FINAL), bytes=FINAL.stat().st_size,
                    first_hour=str(UTC[0]), last_hour=str(UTC[-1]),
                    arrays={k: dict(shape=list(x.shape), dtype=str(x.dtype)) for k, x in arrays.items()}))
    print("elapsed seconds", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
