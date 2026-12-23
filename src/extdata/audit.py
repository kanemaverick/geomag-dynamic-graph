"""Diagnostics for the frozen calendar year. No model fitting or correction."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import sys
from zipfile import ZipFile
import numpy as np
import requests

from build import GRID, HERE, T, KEYS, dump, kyoto, modules, parse_one, reference, require, write_csv
from fetch import cached, urls
from numpy.lib.stride_tricks import sliding_window_view

MONTH = GRID.astype("datetime64[M]").astype(int) % 12 + 1
VARS = ("dst", "bz", "speed", "density", "pressure")
LAGS = (-1, 0, 1)


def rows_valid(dst):
    # Exactly the isolated 60-hour input and complete +1,+2,+3 target convention.
    mask = np.zeros(T, bool)
    mask[59:T-3] = np.isfinite(sliding_window_view(dst, 4)[59:]).all(axis=1)
    return mask


def crosses(dst, eligible):
    events, summary = [], {}
    for thr in [-50, -100]:
        records = []
        for i in np.flatnonzero(np.isfinite(dst) & (dst <= thr)):
            prev = dst[max(0, i-24):i]
            if np.any(prev <= thr):
                continue
            status = "confirmed" if len(prev) == 24 and np.all(np.isfinite(prev)) else (
                     "left_censored" if i < 24 else "gap_censored")
            prior = [bool(i >= k and eligible[i-k]) for k in (1,2,3)]
            records.append(dict(threshold_nT=thr, status=status, index=int(i), time_utc=str(GRID[i]),
                onset_nT=float(dst[i]), observed_prior_hours=int(np.isfinite(prev).sum()),
                pre1=int(prior[0]), pre2=int(prior[1]), pre3=int(prior[2]), all_pre=int(all(prior))))
        ok = [r for r in records if r["status"] == "confirmed"]
        summary[str(thr)] = dict(hours_le=int((dst <= thr).sum()), confirmed=len(ok),
            with_pre1=sum(r["pre1"] for r in ok), with_all_pre=sum(r["all_pre"] for r in ok),
            first_confirmed=ok[0]["time_utc"] if ok else None,
            censored=[r["time_utc"] for r in records if r["status"] != "confirmed"])
        events.extend(records)
    return events, summary


def stats(values):
    n = np.isfinite(values)
    return dict(valid=int(n.sum()), missing=int((~n).sum()), fraction=float(n.mean()),
        min=float(np.nanmin(values)), first_min_utc=str(GRID[np.nanargmin(values)]),
        max=float(np.nanmax(values)), first_max_utc=str(GRID[np.nanargmax(values)]))


def compare_dst(dst, raw):
    kd, versions = kyoto(raw)
    result = {}
    for lag in LAGS:
        obs = dst[1:-1]
        alt = kd[1+lag:T-1+lag]
        valid = np.isfinite(obs) & np.isfinite(alt)
        result[str(lag)] = dict(n=int(valid.sum()), mismatches=int((obs[valid] != alt[valid]).sum()),
                                mae_nT=float(np.abs(obs[valid] - alt[valid]).mean()))
    dates = [s.strip() for s in (raw/"ow_data.html").read_text(errors="replace").splitlines()
             if "Provisional Dst indices" in s]
    return dict(kyoto_col11_14_days=versions, nasa_provisional=dates, kyoto_equal_hours=int((kd == dst).sum()),
                interior_comparison_omni_t_kyoto_t_plus_lag=result)


def wdc_check(raw, b, codes, active_idx, wdc):
    xyz = {}
    for c in ["CBI", "LRV"]:
        xyz_orig = b[:, codes.index(c)]
        match, info = parse_one(c, [raw/f"xyz_{c}.zip"], wdc)
        xyz[c] = dict(n_compared_xyz=int(np.isfinite(match).all(axis=1).sum()),
                      differing_component_masks=int((np.isnan(match) != np.isnan(xyz_orig)).sum()),
                      max_component_abs_diff_nT=float(np.nanmax(np.abs(match-xyz_orig))))
    checks = []
    samples = {"minute_check.zip": "2025-01-01", **{f"minute_{m:02}.zip": f"2025-{m:02}-12" for m in range(1,13)}}
    for archive, day in samples.items():
        start = int((np.datetime64(day,"h") - GRID[0]).astype(int))
        with ZipFile(raw/archive) as z:
            for i in active_idx:
                code = codes[i]
                name = code.lower()+day+".csv"
                if name not in z.namelist():
                    raise ValueError("missing minute reference "+code)
                lines = z.read(name).decode("utf-8").splitlines()
                reader = csv.DictReader(line for line in lines if not line.startswith("#"))
                minutes = np.full((1440,3), np.nan)
                seen = np.zeros(1440, bool)
                for row in reader:
                    stamp = np.datetime64(row["datetime"],"s")
                    sec = int((stamp-np.datetime64(day, "s")).astype(int))
                    j = sec//60
                    require(0 <= j < 1440 and sec%60 == 0 and not seen[j], "minute grid")
                    seen[j] = True
                    minutes[j] = [wdc.parse_float_or_sentinel(row[k])[0] for k in "XYZ"]
                means = minutes.reshape(24,60,3).mean(axis=1)
                times = np.arange(1,23)
                complete = np.isfinite(means[times]).all(axis=1)
                for lag in LAGS:
                    complete &= np.isfinite(b[start+times+lag, i]).all(axis=1)
                times = times[complete]
                row = dict(code=code, date_utc=day, minute_rows=int(seen.sum()), complete_interiors=len(times))
                for lag in LAGS:
                    err = np.abs(means[times]-b[start+times+lag, i])
                    row[f"mae_hour_t{lag:+}_nT"] = float(err.mean()) if err.size else None
                    if lag == 0:
                        row["max_abs_err_t_nT"] = float(err.max()) if err.size else None
                row["lrv_jump_hour_diff_error_X_nT"] = None
                if code == "LRV" and day == "2025-11-12":
                    diff = means[1,0]-means[0,0]
                    row["lrv_jump_hour_diff_error_X_nT"] = float(abs(diff - (b[start+1,i,0] - b[start,i,0])))
                checks.append(row)
    return xyz, checks


def pairs(b, active_idx):
    # Diagnostic only. Remaining 53 columns never qualify but stay in the archive.
    x, y = b[:, active_idx, 0], b[:, active_idx, 1]
    h = np.sqrt(x*x + y*y)
    dh = np.diff(h, axis=0, prepend=np.nan).astype(np.float32).astype(np.float64)
    windows = sliding_window_view(dh, 12, axis=0)
    nvalid = np.zeros(T, int)
    npos = np.zeros(T, int)
    nfinite = np.zeros(T, int)
    # 12 differences require 13 observations, so start from t = 12.
    for start in range(12, T, 144):
        stop = min(start+144, T)
        w = windows[start-11:stop-11]
        mask = np.isfinite(w).astype(float)
        x0 = np.where(mask, w, 0.)
        x = np.where(mask, w - x0.sum(axis=2, keepdims=True)/mask.sum(axis=2,keepdims=True).clip(1), 0.)
        mt = mask.transpose(0,2,1)
        n = mask @ mt
        u = x @ mt
        v = np.maximum(0, (x*x) @ mt - u*u/n.clip(1))
        cov = x @ x.transpose(0,2,1) - u*u.transpose(0,2,1)/n.clip(1)
        den = np.sqrt(v*v.transpose(0,2,1))
        ok = np.triu((n>=10) & (den>1e-6),k=1)
        r = (cov/den.clip(1e-6)).astype(np.float32)
        nvalid[start:stop] = ok.sum(axis=(1,2))
        npos[start:stop] = (ok & (r>=np.float32(.7))).sum(axis=(1,2))
        nfinite[start:stop] = np.triu(n>=10,k=1).sum(axis=(1,2))
    return dh, nfinite, nvalid, npos


def lag_stats(dh, dst):
    dd = np.diff(dst, prepend=np.nan)
    vals = []
    for scope in range(13):
        core = np.arange(2,T-1)
        if scope:
            core = core[np.all(MONTH[core[:,None]+np.array(LAGS)] == scope,axis=1)]
        keep = np.isfinite(dd[core])
        for lag in LAGS:
            keep &= np.isfinite(dh[core+lag])
        idx = core[keep]
        metrics = {}
        for lag in LAGS:
            metrics[f"r_dDst_t_dH_t{lag:+}"] = (float(np.corrcoef(dd[idx],dh[idx+lag])[0,1])
                                                  if len(idx)>2 else None)
        vals.append(dict(period=f"2025-{scope:02}" if scope else "2025", n=int(len(idx)), **metrics))
    return vals


def jumps(code, b, dst, mlat, wdc, qc):
    audit = wdc.audit_station_jumps(code, b, GRID, dst, mlat)
    db = np.diff(b,axis=0)
    steps = []
    if abs(mlat)<55.0:
        for idx in np.flatnonzero((np.abs(db)>qc.STEP_DETECT_THRESH_NT).any(axis=1))+1:
            before = b[max(0,idx-72):idx]
            after = b[idx:idx+72]
            if min(int(np.isfinite(a).all(axis=1).sum()) for a in (before,after)) >= 24:
                shift = np.nanmedian(after,axis=0) - np.nanmedian(before,axis=0)
                if (abs(shift)>qc.STEP_DETECT_THRESH_NT).any():
                    steps.append(dict(time_utc=str(GRID[idx]), shift_nT=shift.tolist()))
    # Original helper reports a capped sample. Count all component jumps directly.
    all_jumps = [dict(time_utc=str(GRID[i+1]), component="XYZ"[j], delta_nT=round(float(db[i,j]),4))
                 for i,j in zip(*np.where(np.abs(db)>1000))]
    return dict(max_abs_dB_1h_nT=audit["max_abs_dB_1h_nT"], jumps_gt_1000=all_jumps,
                isolated_spikes=audit["isolated_spikes"], quiet_steps_24h=audit["quiet_baseline_step_candidates"],
                steps_72h=steps)


def audit(work, data):
    wdc, qc, _ = modules(data)
    reports, raw = work/"reports", work/"raw"
    ref = reference()
    codes = ref["codes"]
    write_csv(reports/"provenance.csv", [cached(raw, k, u) for k,u in urls(codes).items()])
    archive = work/"hourly_2025.npz"
    with np.load(archive, allow_pickle=False) as f:
        a = {k: f[k] for k in KEYS}
    require(np.array_equal(a["time"], GRID), "grid")
    dst, b = a["dst"], a["B"]
    valid = np.isfinite(b).all(axis=2)
    active = valid.sum(axis=1)
    active_idx = np.where(np.isfinite(b).any(axis=(0,2)))[0]
    cov = json.loads((reports/"qc.json").read_text())
    eligible = rows_valid(dst)
    events, crossing_summary = crosses(dst, eligible)
    write_csv(reports/"crossings.csv", events)
    gaps = []

    def missing(field, mask):
        runs = qc.contiguous_runs(np.flatnonzero(mask), GRID)
        gaps.extend(dict(field=field,**r) for r in runs)
        return max((r["n_hours"] for r in runs), default=0)

    omni = {}
    for k in VARS:
        omni[k] = dict(**stats(a[k]), longest_gap=missing(k,~np.isfinite(a[k])))
    joint = np.isfinite(np.stack([a[k] for k in VARS])).all(axis=0)
    missing("omni_any_missing", ~joint)
    rows, anomaly, lags = [], {}, []
    dh, ncommon, nvalid, npos = pairs(b, active_idx)
    for i, code in enumerate(codes):
        info = cov[code]
        n = int(valid[:,i].sum())
        row = dict(index=i, code=code, **{k:ref[k][i] for k in ("lat","lon","mlat","mlon")},
                   http=info["http"], csv_months=len(info["csv_months"]), orientation="|".join(info["orientations"]),
                   quality="|".join(info["data_qualities"]), valid_xyz=n, coverage=n/T, incomplete=T-n,
                   partial=info["pre_qc_partial"], longest_gap=missing(code,~valid[:,i]), qc1=info["qc1"], qc2=info["qc2"])
        if row["partial"]:
            for j,c in enumerate("XYZ"):
                missing(code+"_"+c,~np.isfinite(b[:,i,j]))
        for m in range(1,13):
            row[f"valid_{m:02}"] = int(valid[MONTH==m,i].sum())
        rows.append(row)
        if n:
            anomaly[code] = jumps(code, b[:,i], dst, ref["mlat"][i], wdc, qc)
    for j,i in enumerate(active_idx):
        lags.extend(dict(code=codes[i], **r) for r in lag_stats(dh[:,j],dst))
    no_pair = eligible & (nvalid==0)
    no_positive = eligible & (npos==0)
    missing("issue_no_pair",no_pair)
    missing("issue_no_positive_edge",no_positive)
    missing("in_range_missing_dst_or_target",~eligible & (np.arange(T)>=59) & (np.arange(T)<T-3))
    xyz, minutes = wdc_check(raw, b, codes, active_idx, wdc)
    write_csv(reports/"stations.csv", rows)
    write_csv(reports/"gaps.csv", gaps)
    write_csv(reports/"hourly_coverage.csv", [
        dict(time_utc=str(GRID[i]), active=int(active[i]), partial=int((np.isfinite(b[i]).any(axis=1)&~valid[i]).sum()),
             **{k+"_valid":int(np.isfinite(a[k][i])) for k in VARS}, eligible=int(eligible[i]),
             common_pairs=ncommon[i] if i>=12 else "", valid_pairs=nvalid[i] if i>=12 else "",
             positive_edges=npos[i] if i>=12 else "") for i in range(T)])
    write_csv(reports/"monthly_coverage.csv", [
        dict(month=m, hours=int((MONTH==m).sum()), complete_xyz=int(valid[MONTH==m].sum()),
             fraction=float(valid[MONTH==m].mean()), min_active=int(active[MONTH==m].min()),
             mean_active=float(active[MONTH==m].mean()), issues=int(eligible[MONTH==m].sum()),
             **{k+"_missing":int(np.isnan(a[k][MONTH==m]).sum()) for k in VARS})
        for m in range(1,13)])
    write_csv(reports/"minute_check.csv", minutes)
    write_csv(reports/"lag_check.csv", lags)
    dump(reports/"anomalies.json", anomaly)
    count_audit = {k:sum(len(r[k]) for r in anomaly.values()) for k in
                   ["jumps_gt_1000","isolated_spikes","quiet_steps_24h","steps_72h"]}
    summary = dict(archive=archive.name, bytes=archive.stat().st_size, sha256=wdc.sha256_file(archive),
        n_hours=T, start_utc=str(GRID[0]), end_utc=str(GRID[-1]), active_codes=[codes[i] for i in active_idx],
        xyz_valid=int(valid.sum()), xyz_total=int(valid.size), xyz_coverage=float(valid.mean()),
        xyz_valid_given_archive=float(valid[:,active_idx].mean()),
        active_histogram={str(n):int((active==n).sum()) for n in np.unique(active)},
        mean_active=float(active.mean()), missing_given_archive=int((~valid[:,active_idx]).sum()),
        http_status_counts=dict(Counter(str(v["http"]) for v in cov.values())),
        format_counts={k:dict(sum((Counter(r[k]) for r in cov.values()), Counter()))
                       for k in ("orientations","data_qualities","timestamp_stats")},
        quality_counts={k:sum(v[k] for v in cov.values()) for k in
            ("sentinel_component_count","duplicate_exact","duplicate_conflict","pre_qc_partial","qc1","qc2")},
        anomalies=count_audit, hdz_vs_xyz=xyz,
        minute_checks=dict(station_days=len(minutes), usable_days=sum(int(r["complete_interiors"]>0) for r in minutes),
            interior_hours=sum(r["complete_interiors"] for r in minutes),
            best_aligned_days=sum(int(r["mae_hour_t+0_nT"]<min(r["mae_hour_t-1_nT"],r["mae_hour_t+1_nT"]))
                                  for r in minutes if r["complete_interiors"])),
        f_checked=sum((v["f_consistency"] or {}).get("n_checked",0) for v in cov.values()),
        f_gt50=sum((v["f_consistency"] or {}).get("count_gt_50nT",0) for v in cov.values()),
        omni=omni, omni_joint=int(joint.sum()), dst_check=compare_dst(dst,raw),
        issues=int(eligible.sum()), first_issue=str(GRID[eligible][0]), last_issue=str(GRID[eligible][-1]),
        missing_issues=int(T-62-eligible.sum()), issue_valid_pair_minmax=[int(nvalid[eligible].min()),int(nvalid[eligible].max())],
        zero_pair_issues=int(no_pair.sum()), zero_edge_issues=int(no_positive.sum()),
        zero_pair_complete_windows=int((nvalid[12:]==0).sum()),
        first_crossings=crossing_summary)
    dump(reports/"summary.json",summary)
    dump(reports/"environment.json",dict(python=platform.python_version(),numpy=np.__version__,
         requests=requests.__version__,system=platform.system(),arch=platform.machine(),
         endian=sys.byteorder,thread_cap=1,max_parallel_get=3))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=Path.cwd())
    ap.add_argument("--data", type=Path, default=HERE.parent/"data")
    args = ap.parse_args()
    audit(args.work, args.data)
