"""Quantify differences in overlapping 2-day margins, without modifying output."""
from __future__ import annotations

import calendar
import csv
import netCDF4 as nc
import numpy as np

from bas import N_BINS, fields
from sources import NC, LOG, require


def fragment(ds, ym, start):
    v = fields(ym)
    lo, hi = np.searchsorted(ds[v["indices"]][0, :], np.array([start, start+576])*N_BINS+1)
    sub = slice(lo, hi)
    idx = ds[v["indices"]][0, sub].data.astype(np.int64)-1
    tick, cell = np.divmod(idx, N_BINS)
    code = ds[v["contrib_stations"]][:, sub].data.view(np.uint8).astype(np.int64)
    key = (tick-start)*2**24 + code[0]*65536 + code[1]*256 + code[2]
    B = np.stack([ds[v[k]][0, sub].filled(np.nan) for k in ("r", "theta", "phi")], axis=1)
    return key, cell, B


def run():
    with (LOG/"bas_monthly.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    results = []
    with nc.Dataset(NC) as ds:
        for prev, cur in zip(rows, rows[1:]):
            a, b = prev["month"], cur["month"]
            if cur["prev_overlap_equal"] == "True":
                continue
            start = calendar.monthrange(int(a[:4]), int(a[4:]))[1]*288
            left, cl, xl = fragment(ds, a, start)
            right, cr, xr = fragment(ds, b, 0)
            require(len(left) == int(prev["last_overlap_rows"]) and len(right) == int(cur["first_overlap_rows"]), b)
            common, il, ir = np.intersect1d(left, right, assume_unique=True, return_indices=True)
            err = np.max(np.abs(xl[il]-xr[ir]), axis=1)
            results.append(dict(left=a, right=b, common_station_slots=len(common), left_only=len(left)-len(common),
                                right_only=len(right)-len(common), changed_cell=int((cl[il] != cr[ir]).sum()),
                                changed_triplet=int((err > 0).sum()), max_abs_difference_nT=float(err.max())))
    with (LOG/"different_overlaps.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print("differing margins", len(results), {k: sum(r[k] for r in results) for k in list(results[0])[2:7]})
    print("max absolute component difference nT", max(r["max_abs_difference_nT"] for r in results))


if __name__ == "__main__":
    run()
