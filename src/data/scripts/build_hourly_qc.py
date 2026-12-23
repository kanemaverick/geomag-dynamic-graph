#!/usr/bin/env python3
"""Build Dst-independent, strictly causal physical QC dataset hourly_qc.npz
from frozen hourly.npz without modifying hourly.npz.

QC Rules (strictly causal & Dst-independent; reference medians use ONLY 2012-2021
training period, zero val/test or future-hour lookahead):
  - QC-1 (Pointwise absolute-field physical range):
      Mask (t, i, :) = NaN if F = sqrt(X^2 + Y^2 + Z^2) < 18,000 nT or > 75,000 nT.
      Eliminates variation-only / saturated records (MOS 2012-01-31..2014-07-09T09).
  - QC-2 (Gross component/magnitude departure from training-period physical reference):
      Using per-station median (X_ref, Y_ref, Z_ref, F_ref) computed over QC-1-valid
      training-period (2012-2021) hours:
        * |mlat| < 60 deg: mask if |F - F_ref| > 2000 nT or max_c |B_c - B_ref,c| > 2000 nT.
        * |mlat| >= 60 deg (auroral/polar): mask if |F - F_ref| > 3500 nT or max_c |B_c - B_ref,c| > 3500 nT.
      Eliminates transition-hour blends & gross spikes (MOS 2014-07-09T10, 2014-07-25T08..11,
      2015-01-29T09..11) while preserving genuine extreme geomagnetic storms.
  - Note on post-hoc 1h reversal spikes (e.g., MOS 2015-01-30T08):
      Disclosed in wdc_audit.json / DATA_AUDIT_REPORT.md only; NOT masked because
      detecting a 1h reversal uses t+1 (future) data.
  - Baseline pier steps (LSA & WMQ at 2020-01-01T00):
      Valid absolute observations are PRESERVED before and after the step; step timestamps
      are logged in hourly_qc_report.json so downstream differencing masks only the single
      cross-step transition (t-1 -> t).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent

F_MIN_NT = 18000.0
F_MAX_NT = 75000.0
DEV_THRESH_MIDLOW_NT = 2000.0
DEV_THRESH_HIGHLAT_NT = 3500.0
HIGHLAT_MLAT_DEG = 60.0
STEP_DETECT_THRESH_NT = 250.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def contiguous_runs(indices: np.ndarray, time_arr: np.ndarray) -> list[dict]:
    if len(indices) == 0:
        return []
    splits = np.where(np.diff(indices) > 1)[0] + 1
    runs = []
    for grp in np.split(indices, splits):
        runs.append({
            "start_utc": str(time_arr[int(grp[0])]),
            "end_utc": str(time_arr[int(grp[-1])]),
            "n_hours": int(len(grp)),
        })
    return runs


def main() -> None:
    src_path = DATA_DIR / "hourly.npz"
    dst_path = DATA_DIR / "hourly_qc.npz"
    if not src_path.exists():
        raise FileNotFoundError(f"Missing frozen input {src_path}")

    input_sha256 = sha256_file(src_path)

    with np.load(src_path, allow_pickle=False) as d:
        arrays = {k: d[k].copy() for k in d.files}

    time_arr = arrays["time"]
    codes = arrays["codes"].tolist()
    mlat = arrays["mlat"]
    B_orig = arrays["B"]
    B_qc = B_orig.copy()

    years_of_time = time_arr.astype("datetime64[Y]").astype(int) + 1970
    train_mask = (years_of_time >= 2012) & (years_of_time <= 2021)

    F_orig = np.sqrt(np.sum(B_orig ** 2, axis=2))
    finite_vec = np.all(np.isfinite(B_orig), axis=2)

    mask_qc1 = finite_vec & ((F_orig < F_MIN_NT) | (F_orig > F_MAX_NT))
    B_qc[mask_qc1] = np.nan

    mask_qc2 = np.zeros_like(finite_vec, dtype=bool)
    affected_stations = {}
    step_transitions = []

    for i, code in enumerate(codes):
        valid_train_qc1 = train_mask & np.all(np.isfinite(B_qc[:, i, :]), axis=1)
        if not np.any(valid_train_qc1):
            continue
        b_ref = np.median(B_qc[valid_train_qc1, i, :], axis=0)
        f_ref = float(np.median(F_orig[valid_train_qc1, i]))
        thresh = DEV_THRESH_HIGHLAT_NT if abs(float(mlat[i])) >= HIGHLAT_MLAT_DEG else DEV_THRESH_MIDLOW_NT

        still_valid = np.all(np.isfinite(B_qc[:, i, :]), axis=1)
        dev_f = np.abs(F_orig[:, i] - f_ref)
        dev_c = np.max(np.abs(B_qc[:, i, :] - b_ref[None, :]), axis=1)
        bad2 = still_valid & ((dev_f > thresh) | (dev_c > thresh))
        mask_qc2[:, i] = bad2
        B_qc[bad2, i, :] = np.nan

        n1 = int(np.sum(mask_qc1[:, i]))
        n2 = int(np.sum(bad2))
        if n1 > 0 or n2 > 0:
            qc1_idx = np.where(mask_qc1[:, i])[0]
            qc2_idx = np.where(bad2)[0]
            affected_stations[code] = {
                "mlat_deg": round(float(mlat[i]), 3),
                "train_ref_XYZ_nT": [round(float(x), 2) for x in b_ref],
                "train_ref_F_nT": round(f_ref, 2),
                "qc1_masked_hours": n1,
                "qc1_first_last_utc": [str(time_arr[int(qc1_idx[0])]), str(time_arr[int(qc1_idx[-1])])] if n1 else None,
                "qc1_n_contiguous_runs": len(contiguous_runs(qc1_idx, time_arr)) if n1 else 0,
                "qc2_masked_hours": n2,
                "qc2_runs": contiguous_runs(qc2_idx, time_arr),
                "qc2_examples": [
                    {
                        "time_utc": str(time_arr[int(k)]),
                        "orig_XYZ_nT": [round(float(x), 1) for x in B_orig[int(k), i, :]],
                        "orig_F_nT": round(float(F_orig[int(k), i]), 1),
                    }
                    for k in qc2_idx[:15]
                ],
                "total_masked_hours": n1 + n2,
            }

        if abs(float(mlat[i])) < 55.0:
            b_clean = B_qc[:, i, :]
            db = np.diff(b_clean, axis=0)
            cand_t = np.where(np.any(np.isfinite(db) & (np.abs(db) > STEP_DETECT_THRESH_NT), axis=1))[0]
            for idx in cand_t:
                t_idx = int(idx + 1)
                lo = max(0, t_idx - 72)
                hi = min(len(time_arr), t_idx + 72)
                pre = b_clean[lo:t_idx]
                post = b_clean[t_idx:hi]
                if np.sum(np.all(np.isfinite(pre), axis=1)) >= 24 and np.sum(np.all(np.isfinite(post), axis=1)) >= 24:
                    med_shift = np.nanmedian(post, axis=0) - np.nanmedian(pre, axis=0)
                    if np.any(np.abs(med_shift) > STEP_DETECT_THRESH_NT):
                        step_transitions.append({
                            "code": code,
                            "mlat_deg": round(float(mlat[i]), 3),
                            "prev_utc": str(time_arr[t_idx - 1]),
                            "step_utc": str(time_arr[t_idx]),
                            "delta_1h_XYZ_nT": [round(float(x), 2) for x in db[idx]],
                            "median_72h_shift_XYZ_nT": [round(float(x), 2) for x in med_shift],
                            "recommended_handling": "Preserve valid absolute values; mask only cross-step 1h/rolling difference across step_utc.",
                        })

    arrays["B"] = B_qc
    tmp = dst_path.with_name(dst_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, dst_path)

    with np.load(dst_path, allow_pickle=False) as check:
        assert check.files == list(arrays.keys())
        assert check["B"].shape == B_orig.shape

    output_sha256 = sha256_file(dst_path)

    valid_qc = np.all(np.isfinite(B_qc), axis=2)
    val_mask = years_of_time == 2022
    test_mask = (years_of_time >= 2023) & (years_of_time <= 2024)

    report = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "input_file": "hourly.npz",
        "input_sha256": input_sha256,
        "output_file": "hourly_qc.npz",
        "output_bytes": dst_path.stat().st_size,
        "output_sha256": output_sha256,
        "qc_rules": {
            "dst_independent": True,
            "strictly_causal": True,
            "qc1_physical_F_range_nT": [F_MIN_NT, F_MAX_NT],
            "qc2_train_ref_max_dev_midlow_nT": DEV_THRESH_MIDLOW_NT,
            "qc2_train_ref_max_dev_highlat_nT": DEV_THRESH_HIGHLAT_NT,
            "highlat_boundary_abs_mlat_deg": HIGHLAT_MLAT_DEG,
        },
        "summary": {
            "total_qc1_masked_station_hours": int(np.sum(mask_qc1)),
            "total_qc2_masked_station_hours": int(np.sum(mask_qc2)),
            "total_masked_station_hours": int(np.sum(mask_qc1 | mask_qc2)),
            "affected_station_count": len(affected_stations),
            "post_qc_coverage": {
                "train_2012_2021": round(float(np.mean(valid_qc[train_mask])), 4),
                "val_2022": round(float(np.mean(valid_qc[val_mask])), 4),
                "test_2023_2024": round(float(np.mean(valid_qc[test_mask])), 4),
                "overall_2012_2024": round(float(np.mean(valid_qc)), 4),
            },
        },
        "affected_stations": affected_stations,
        "baseline_step_transitions_preserved": step_transitions,
    }
    (DATA_DIR / "hourly_qc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Built {dst_path} ({dst_path.stat().st_size / 1e6:.2f} MB), SHA256={output_sha256}")
    print(f"Input hourly.npz SHA256={input_sha256}")
    print(f"Masked station-hours: QC-1={report['summary']['total_qc1_masked_station_hours']}, "
          f"QC-2={report['summary']['total_qc2_masked_station_hours']}, "
          f"stations={list(affected_stations.keys())}")


if __name__ == "__main__":
    main()
