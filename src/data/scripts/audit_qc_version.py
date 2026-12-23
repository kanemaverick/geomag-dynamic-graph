#!/usr/bin/env python3
"""Read-only version audit comparing frozen hourly.npz and frozen hourly_qc.npz
(without modifying either file). Computes per-array SHA256 hashes, exact diffs,
and post-QC per-year/per-station effective coverage tables.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent
YEARS = list(range(2012, 2025))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c.dtype).encode("ascii"))
    h.update(str(c.shape).encode("ascii"))
    h.update(c.tobytes())
    return h.hexdigest()


def main() -> None:
    p_orig = DATA_DIR / "hourly.npz"
    p_qc = DATA_DIR / "hourly_qc.npz"

    with np.load(p_orig, allow_pickle=False) as d0, np.load(p_qc, allow_pickle=False) as d1:
        assert d0.files == d1.files
        h0 = {k: sha256_array(d0[k]) for k in d0.files}
        h1 = {k: sha256_array(d1[k]) for k in d1.files}

        time_arr = d1["time"]
        codes = d1["codes"].tolist()
        B0 = d0["B"]
        B1 = d1["B"]

    years_of_time = time_arr.astype("datetime64[Y]").astype(int) + 1970
    train_mask = (years_of_time >= 2012) & (years_of_time <= 2021)
    val_mask = years_of_time == 2022
    test_mask = (years_of_time >= 2023) & (years_of_time <= 2024)

    v0 = np.all(np.isfinite(B0), axis=2)
    v1 = np.all(np.isfinite(B1), axis=2)
    masked = v0 & (~v1)
    # Verify no finite value was altered except masking to NaN
    both_valid = v0 & v1
    max_val_diff = float(np.max(np.abs(B0[both_valid] - B1[both_valid]))) if np.any(both_valid) else 0.0
    assert max_val_diff == 0.0, f"Unexpected non-mask value diff: {max_val_diff}"

    # Per-year post-QC effective coverage
    global_by_year = {}
    for yr in YEARS:
        m = years_of_time == yr
        per_st = np.mean(v1[m], axis=0)
        global_by_year[str(yr)] = {
            "mean_station_coverage": round(float(np.mean(per_st)), 4),
            "median_station_coverage": round(float(np.median(per_st)), 4),
            "stations_ge_90pct": int(np.sum(per_st >= 0.90)),
            "stations_ge_50pct": int(np.sum(per_st >= 0.50)),
            "stations_with_any_data": int(np.sum(per_st > 0.0)),
            "mean_active_stations_per_hour": round(float(np.mean(np.sum(v1[m], axis=1))), 2),
        }

    y_rows = []
    for i, code in enumerate(codes):
        row = {"code": code}
        for yr in YEARS:
            m = years_of_time == yr
            row[str(yr)] = round(float(np.mean(v1[m, i])), 4)
        row["train_2012_2021"] = round(float(np.mean(v1[train_mask, i])), 4)
        row["val_2022"] = round(float(np.mean(v1[val_mask, i])), 4)
        row["test_2023_2024"] = round(float(np.mean(v1[test_mask, i])), 4)
        row["overall_2012_2024"] = round(float(np.mean(v1[:, i])), 4)
        row["qc_masked_hours"] = int(np.sum(masked[:, i]))
        y_rows.append(row)

    mean_row = {"code": "MEAN_ALL_68"}
    for yr in YEARS:
        mean_row[str(yr)] = global_by_year[str(yr)]["mean_station_coverage"]
    mean_row["train_2012_2021"] = round(float(np.mean(v1[train_mask])), 4)
    mean_row["val_2022"] = round(float(np.mean(v1[val_mask])), 4)
    mean_row["test_2023_2024"] = round(float(np.mean(v1[test_mask])), 4)
    mean_row["overall_2012_2024"] = round(float(np.mean(v1)), 4)
    mean_row["qc_masked_hours"] = int(np.sum(masked))
    y_rows.append(mean_row)

    with (DATA_DIR / "yearly_coverage_qc.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(y_rows[0].keys()))
        w.writeheader()
        w.writerows(y_rows)

    orig_sum_path = DATA_DIR / "station_summary.csv"
    if orig_sum_path.exists():
        with orig_sum_path.open("r", encoding="utf-8") as fp:
            s_rows = list(csv.DictReader(fp))
        qc_map = {r["code"]: r for r in y_rows if r["code"] != "MEAN_ALL_68"}
        out_s = []
        for r in s_rows:
            nr = dict(r)
            q = qc_map[r["code"]]
            nr["train_cov_2012_2021"] = q["train_2012_2021"]
            nr["val_cov_2022"] = q["val_2022"]
            nr["test_cov_2023_2024"] = q["test_2023_2024"]
            nr["overall_cov_2012_2024"] = q["overall_2012_2024"]
            nr["qc_masked_hours"] = q["qc_masked_hours"]
            out_s.append(nr)
        with (DATA_DIR / "station_summary_qc.csv").open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(out_s[0].keys()))
            w.writeheader()
            w.writerows(out_s)

    diff_out = {
        "hourly_npz_file_sha256": sha256_file(p_orig),
        "hourly_npz_bytes": p_orig.stat().st_size,
        "hourly_qc_npz_file_sha256": sha256_file(p_qc),
        "hourly_qc_npz_bytes": p_qc.stat().st_size,
        "per_array_sha256_hourly": h0,
        "per_array_sha256_hourly_qc": h1,
        "per_array_status": {k: ("IDENTICAL" if h0[k] == h1[k] else "MODIFIED") for k in h0},
        "max_value_diff_on_unmasked": max_val_diff,
        "total_masked_station_hours": int(np.sum(masked)),
        "masked_by_station": {codes[i]: int(np.sum(masked[:, i])) for i in range(len(codes)) if np.any(masked[:, i])},
        "post_qc_coverage": {
            "train_2012_2021": round(float(np.mean(v1[train_mask])), 4),
            "val_2022": round(float(np.mean(v1[val_mask])), 4),
            "test_2023_2024": round(float(np.mean(v1[test_mask])), 4),
            "overall_2012_2024": round(float(np.mean(v1)), 4),
            "by_year": global_by_year,
        },
    }
    (DATA_DIR / "hourly_qc_version_diff.json").write_text(json.dumps(diff_out, indent=2), encoding="utf-8")
    print(json.dumps(diff_out, indent=2))


if __name__ == "__main__":
    main()
