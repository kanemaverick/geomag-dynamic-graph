#!/usr/bin/env python3
"""Independent minute-level SuperMAG synchronization test for solar wind dynamic
pressure pulses during northward IMF (Vidal-Luengo & Moldwin, 2021; DOI: 10.7302/keks-rg16).

Reads ONLY ground_magnetometers and OMNI_1MIN text files from main.zip (or an
unpacked raw directory via --raw-dir). Never executes anything inside the archive.

Outputs (written into study/pulse/):
  - supermag_acknowledgements.txt (UTF-8, verified across all 37 files, no personal contacts)
  - pulse_data_audit.json (archive hashes, row/sentinel/range/timestamp/OMNI audit)
  - pulse_summary_metrics.csv (all main, threshold, CM-removed, drop-max, NEZ/E/Z, surrogate, sector stats)
  - pulse_per_event_results.csv (all 37 events, including event_15 exclusion audit)
  - pulse_epoch_curves.csv (-15..+25 min superposed epoch mean/median/IQR curves)
  - pulse_snapshot_event01.json (exact pre/post network snapshot for pre-specified first valid event)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np

PULSE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ZIP = PULSE_DIR / "main.zip"
DEFAULT_RAW_DIR = PULSE_DIR / "pulse_raw"
DEFAULT_CATALOG = PULSE_DIR / "event-times.csv"

WIN_START = -35      # relative minutes for raw N, E, Z
WIN_END = 25         # inclusive -> 61 minutes (-35..+25), 60 first diffs (-34..+25)
DIFF_START = -34
EVAL_START = -15     # 41 evaluation minutes (-15..+25)
EVAL_END = 25
ROLL_LEN = 20        # trailing 20 first-differences
MIN_JOINT = 17       # >=17 jointly valid diffs in 20-min window
MIN_JOINT_DROP1 = 16 # >=16 jointly valid diffs in 19-min leave-one-peak-out window
PRE_RANGE = (-10, -5)
POST_RANGE = (3, 8)
MAX_STATIONS = 80
MIN_COMPLETENESS = 55  # >=55/61 (~90.2%) valid minutes in [-35, +25]
SENTINEL = 999999.0
N_BOOT = 10000
N_SURROGATES = 200
RNG_SEED = 20261223


def file_hashes(path: Path) -> dict[str, str]:
    h1 = hashlib.sha1()
    h256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h1.update(chunk)
            h256.update(chunk)
    return {"sha1": h1.hexdigest(), "sha256": h256.hexdigest(), "bytes": path.stat().st_size}


def read_member_text(zip_path: Path | None, raw_dir: Path | None, rel_path: str) -> str:
    if zip_path is not None and zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            return zf.read(rel_path).decode("utf-8", errors="replace")
    if raw_dir is not None:
        p = raw_dir / rel_path
        if p.exists():
            return p.read_text(encoding="utf-8", errors="replace")
    raise FileNotFoundError(f"Cannot locate {rel_path} in zip={zip_path} or raw_dir={raw_dir}")


def extract_ack_block(text: str) -> str:
    m = re.search(
        r"(For the ground magnetometer data we gratefully acknowledge:.*?)(?:\n\s*\*{5,})",
        text,
        re.S,
    )
    if not m:
        raise ValueError("Could not find SuperMAG acknowledgement block in header")
    block = m.group(1).strip()
    # Safety check: ensure no private phone/email/street contact leaked into ack
    assert "@" not in block and "240-228" not in block, "Unexpected personal contact inside ack block"
    return block


def parse_supermag_event(text: str, t0_min: dt.datetime) -> dict:
    lines = text.splitlines()
    sep_idx = next(i for i, ln in enumerate(lines) if ln.startswith("===="))
    i = sep_idx + 1

    # Store per-minute dicts for rel in [WIN_START, WIN_END]
    n_win = WIN_END - WIN_START + 1  # 61
    station_data: dict[str, np.ndarray] = {}  # stid -> (61, 7) [N, E, Z, MLT, MLAT, DECL, SZA]
    rel_minutes_seen: list[int] = []

    declared_rows = 0
    actual_rows = 0
    stnum_mismatches = 0
    duplicate_rows = 0
    sentinel_hits = 0
    ranges = {k: [math.inf, -math.inf] for k in ("N", "E", "Z", "MLT", "MLAT", "DECL", "SZA")}

    while i < len(lines):
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue
        hdr = ln.split()
        if len(hdr) != 7:
            raise ValueError(f"Bad minute header: {ln}")
        yr, mo, dy, hr, mt, sc, stnum = map(int, hdr)
        ts = dt.datetime(yr, mo, dy, hr, mt, sc)
        rel = int((ts - t0_min).total_seconds() // 60)
        rel_minutes_seen.append(rel)
        declared_rows += stnum
        i += 1

        seen_this_min: set[str] = set()
        actual_this_min = 0
        in_win = WIN_START <= rel <= WIN_END
        w_idx = rel - WIN_START

        for _ in range(stnum):
            if i >= len(lines):
                break
            parts = lines[i].split()
            i += 1
            actual_this_min += 1
            stid = parts[0]
            if stid in seen_this_min:
                duplicate_rows += 1
            seen_this_min.add(stid)

            vals = [float(x) for x in parts[1:8]]
            clean = []
            for cname, v in zip(("N", "E", "Z", "MLT", "MLAT", "DECL", "SZA"), vals):
                if abs(v - SENTINEL) < 1e-3 or not math.isfinite(v):
                    sentinel_hits += 1
                    clean.append(math.nan)
                else:
                    if v < ranges[cname][0]:
                        ranges[cname][0] = v
                    if v > ranges[cname][1]:
                        ranges[cname][1] = v
                    clean.append(v)

            if in_win:
                if stid not in station_data:
                    station_data[stid] = np.full((n_win, 7), np.nan, dtype=np.float64)
                station_data[stid][w_idx, :] = clean

        actual_rows += actual_this_min
        if actual_this_min != stnum:
            stnum_mismatches += 1

    return {
        "station_data": station_data,
        "min_rel": min(rel_minutes_seen) if rel_minutes_seen else None,
        "max_rel": max(rel_minutes_seen) if rel_minutes_seen else None,
        "n_minute_headers": len(rel_minutes_seen),
        "declared_rows": declared_rows,
        "actual_rows": actual_rows,
        "stnum_mismatches": stnum_mismatches,
        "duplicate_rows": duplicate_rows,
        "sentinel_hits": sentinel_hits,
        "ranges": ranges,
    }


def parse_omni_1min(text: str, t0_min: dt.datetime) -> dict:
    """Parse event_XX_OMNI_1MIN.txt onto relative minutes [-15, +25] and full span."""
    eval_len = EVAL_END - EVAL_START + 1
    symh = np.full(eval_len, np.nan, dtype=np.float64)
    bz = np.full(eval_len, np.nan, dtype=np.float64)
    dynp = np.full(eval_len, np.nan, dtype=np.float64)
    rel_list = []

    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("%"):
            continue
        p = s.split()
        yr, mo, dy, hr, mt, sc = map(int, p[:6])
        ts = dt.datetime(yr, mo, dy, hr, mt, sc)
        rel = int((ts - t0_min).total_seconds() // 60)
        rel_list.append(rel)
        if EVAL_START <= rel <= EVAL_END:
            idx = rel - EVAL_START
            symh[idx] = float(p[6])
            bz[idx] = float(p[9])
            dynp[idx] = float(p[11])

    return {
        "symh": symh,
        "bz": bz,
        "dynp": dynp,
        "min_rel": min(rel_list) if rel_list else None,
        "max_rel": max(rel_list) if rel_list else None,
        "n_rows": len(rel_list),
    }


def pairwise_corr_matrix(X: np.ndarray, min_joint: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact pairwise Pearson correlation matrix (M, M) and valid-pair mask (M, M).

    X has shape (W, M) with NaN for missing values. Means and variances are computed
    strictly over jointly finite timestamps for each pair (i, j).
    """
    W, M = X.shape
    finite = np.isfinite(X)
    all_ok_cols = np.all(finite, axis=0)

    R = np.full((M, M), np.nan, dtype=np.float64)
    valid_pair = np.zeros((M, M), dtype=bool)

    # Fast exact vectorized path for complete columns
    ok_idx = np.where(all_ok_cols)[0]
    if len(ok_idx) >= 2 and W >= min_joint:
        Xc = X[:, ok_idx]
        Xc_zm = Xc - np.mean(Xc, axis=0, keepdims=True)
        norms = np.sqrt(np.sum(Xc_zm * Xc_zm, axis=0))
        good_var = norms > 1e-12
        if np.any(good_var):
            g_idx = ok_idx[good_var]
            Xn = Xc_zm[:, good_var] / norms[good_var][None, :]
            Rc = np.clip(Xn.T @ Xn, -1.0, 1.0)
            R[np.ix_(g_idx, g_idx)] = Rc
            valid_pair[np.ix_(g_idx, g_idx)] = True

    # Exact pairwise computation for any column containing NaN
    bad_idx = np.where(~all_ok_cols)[0]
    if len(bad_idx) > 0:
        for i in bad_idx:
            fi = finite[:, i]
            xi = X[:, i]
            for j in range(M):
                if j == i:
                    continue
                if j in bad_idx and j < i:
                    continue
                m = fi & finite[:, j]
                cnt = int(np.sum(m))
                if cnt < min_joint:
                    continue
                a = xi[m]
                b = X[m, j]
                a0 = a - np.mean(a)
                b0 = b - np.mean(b)
                na = math.sqrt(float(np.dot(a0, a0)))
                nb = math.sqrt(float(np.dot(b0, b0)))
                if na > 1e-12 and nb > 1e-12:
                    val = max(-1.0, min(1.0, float(np.dot(a0, b0)) / (na * nb)))
                    R[i, j] = R[j, i] = val
                    valid_pair[i, j] = valid_pair[j, i] = True

    np.fill_diagonal(valid_pair, False)
    np.fill_diagonal(R, np.nan)
    return R, valid_pair


def pairwise_vector_nez_corr(U: np.ndarray, min_joint: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 3-component vector NEZ correlation matrix (M, M).

    U has shape (W, M, 3). For each pair (i, j), let S_ij be timestamps where all 3
    components are finite for both i and j. Subtract per-component time mean over S_ij
    and compute normalized inner product sum_t (u_i(t) . u_j(t)) / (||u_i||_F ||u_j||_F).
    """
    W, M, _ = U.shape
    finite = np.all(np.isfinite(U), axis=2)  # (W, M)
    all_ok_cols = np.all(finite, axis=0)

    R = np.full((M, M), np.nan, dtype=np.float64)
    valid_pair = np.zeros((M, M), dtype=bool)

    ok_idx = np.where(all_ok_cols)[0]
    if len(ok_idx) >= 2 and W >= min_joint:
        Uc = U[:, ok_idx, :]  # (W, K, 3)
        Uc_zm = Uc - np.mean(Uc, axis=0, keepdims=True)
        # Flatten (W, 3) -> (3W, K)
        Uf = np.transpose(Uc_zm, (0, 2, 1)).reshape(W * 3, len(ok_idx))
        norms = np.sqrt(np.sum(Uf * Uf, axis=0))
        good_var = norms > 1e-12
        if np.any(good_var):
            g_idx = ok_idx[good_var]
            Un = Uf[:, good_var] / norms[good_var][None, :]
            Rc = np.clip(Un.T @ Un, -1.0, 1.0)
            R[np.ix_(g_idx, g_idx)] = Rc
            valid_pair[np.ix_(g_idx, g_idx)] = True

    bad_idx = np.where(~all_ok_cols)[0]
    if len(bad_idx) > 0:
        for i in bad_idx:
            fi = finite[:, i]
            ui = U[:, i, :]
            for j in range(M):
                if j == i or (j in bad_idx and j < i):
                    continue
                m = fi & finite[:, j]
                if int(np.sum(m)) < min_joint:
                    continue
                a = ui[m, :]
                b = U[m, j, :]
                a0 = a - np.mean(a, axis=0, keepdims=True)
                b0 = b - np.mean(b, axis=0, keepdims=True)
                na = math.sqrt(float(np.sum(a0 * a0)))
                nb = math.sqrt(float(np.sum(b0 * b0)))
                if na > 1e-12 and nb > 1e-12:
                    val = max(-1.0, min(1.0, float(np.sum(a0 * b0)) / (na * nb)))
                    R[i, j] = R[j, i] = val
                    valid_pair[i, j] = valid_pair[j, i] = True

    np.fill_diagonal(valid_pair, False)
    np.fill_diagonal(R, np.nan)
    return R, valid_pair


def density_from_corr(
    R: np.ndarray,
    valid_pair: np.ndarray,
    thr: float,
    pair_mask: np.ndarray | None = None,
) -> tuple[float, int, int]:
    """Return (density, n_edges, n_valid_pairs) on upper triangle."""
    M = R.shape[0]
    iu, ju = np.triu_indices(M, k=1)
    vp = valid_pair[iu, ju]
    if pair_mask is not None:
        vp = vp & pair_mask[iu, ju]
    n_valid = int(np.sum(vp))
    if n_valid == 0:
        return math.nan, 0, 0
    r_vals = R[iu, ju][vp]
    n_edges = int(np.sum(r_vals >= thr))
    return n_edges / n_valid, n_edges, n_valid


def exact_two_sided_sign_p(k_pos: int, n_nonzero: int) -> float:
    if n_nonzero == 0:
        return 1.0
    k = min(k_pos, n_nonzero - k_pos)
    tail = sum(math.comb(n_nonzero, j) for j in range(0, k + 1)) / (2.0 ** n_nonzero)
    return min(1.0, 2.0 * tail)


def wilcoxon_approx_p(diffs: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank normal-approximation p-value (tie-corrected)."""
    d = diffs[np.isfinite(diffs) & (np.abs(diffs) > 1e-15)]
    n = len(d)
    if n < 2:
        return 1.0
    abs_d = np.abs(d)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j + 1
    w_plus = float(np.sum(ranks[d > 0]))
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var <= 0:
        return 1.0
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(var)
    return math.erfc(max(0.0, z) / math.sqrt(2.0))


def summarize_paired(pre: np.ndarray, post: np.ndarray, rng: np.random.Generator) -> dict:
    valid = np.isfinite(pre) & np.isfinite(post)
    p0 = pre[valid]
    p1 = post[valid]
    diff = p1 - p0
    n = len(diff)
    if n == 0:
        return {"n_events": 0}
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    boot_meds = np.median(diff[idx], axis=1)
    m_lo, m_hi = np.percentile(boot_meds, [2.5, 97.5])
    n_inc = int(np.sum(diff > 0))
    n_dec = int(np.sum(diff < 0))
    return {
        "n_events": int(n),
        "pre_mean": round(float(np.mean(p0)), 5),
        "pre_median": round(float(np.median(p0)), 5),
        "post_mean": round(float(np.mean(p1)), 5),
        "post_median": round(float(np.median(p1)), 5),
        "diff_mean": round(float(np.mean(diff)), 5),
        "diff_boot_ci95_lo": round(float(ci_lo), 5),
        "diff_boot_ci95_hi": round(float(ci_hi), 5),
        "diff_median": round(float(np.median(diff)), 5),
        "diff_med_ci95_lo": round(float(m_lo), 5),
        "diff_med_ci95_hi": round(float(m_hi), 5),
        "diff_iqr": round(float(np.percentile(diff, 75) - np.percentile(diff, 25)), 5),
        "n_increased": n_inc,
        "pct_increased": round(100.0 * n_inc / n, 2),
        "sign_test_p": float(f"{exact_two_sided_sign_p(n_inc, n_inc + n_dec):.4e}"),
        "wilcoxon_p": float(f"{wilcoxon_approx_p(diff):.4e}"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze SuperMAG dynamic pressure pulse synchronization.")
    ap.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP, help="Path to University of Michigan main.zip")
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Fallback unpacked pulse_raw directory")
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG, help="Path to event-times.csv")
    ap.add_argument("--out-dir", type=Path, default=PULSE_DIR, help="Output directory")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    zip_path = args.zip_path if args.zip_path and args.zip_path.exists() else None
    raw_dir = args.raw_dir if args.raw_dir and args.raw_dir.exists() else None
    if zip_path is None and raw_dir is None:
        raise FileNotFoundError("Neither --zip-path nor --raw-dir exists.")

    archive_info = file_hashes(zip_path) if zip_path is not None else {"mode": "raw_dir", "path": str(raw_dir)}

    with args.catalog.open("r", encoding="utf-8") as f:
        catalog = list(csv.DictReader(f))

    eval_taus = np.arange(EVAL_START, EVAL_END + 1)  # -15..+25 (41 mins)
    pre_mask = (eval_taus >= PRE_RANGE[0]) & (eval_taus <= PRE_RANGE[1])
    post_mask = (eval_taus >= POST_RANGE[0]) & (eval_taus <= POST_RANGE[1])

    rng = np.random.default_rng(RNG_SEED)

    # Track global audit stats
    ack_variants: dict[str, list[int]] = {}
    audit_totals = {
        "n_events_catalog": len(catalog),
        "total_minute_headers": 0,
        "total_declared_rows": 0,
        "total_actual_rows": 0,
        "stnum_mismatches": 0,
        "duplicate_rows": 0,
        "sentinel_999999_hits": 0,
    }
    global_ranges = {k: [math.inf, -math.inf] for k in ("N", "E", "Z", "MLT", "MLAT", "DECL", "SZA")}

    series_keys = [
        "main_dN_r07",
        "dN_r06",
        "dN_r08",
        "cm_removed_r07",
        "cm_removed_r06",
        "cm_removed_r08",
        "drop_max_min_r07_j16",
        "drop_max_min_r07_j17",
        "nez_vec_r07",
        "dE_r07",
        "dZ_r07",
        "surr_circ_r07",
        "lat_auroral_lt70_r07",
        "lat_polar_ge70_r07",
        "lat_cross_r07",
        "sec_dayside_r07",
        "sec_nightside_r07",
        "sec_cross_r07",
    ]
    epoch_curves: dict[str, list[np.ndarray]] = {k: [] for k in series_keys}
    omni_dynp_list: list[np.ndarray] = []
    omni_symh_list: list[np.ndarray] = []
    omni_bz_list: list[np.ndarray] = []
    per_event_rows: list[dict] = []
    snapshot_saved = False
    valid_event_kinds: list[str] = []
    valid_event_dp: list[float] = []
    surrogate_all_diffs: list[np.ndarray] = []  # (E_valid, N_SURROGATES)

    print(f"Processing {len(catalog)} events from {'ZIP' if zip_path else 'RAW_DIR'}...", flush=True)

    for ev in catalog:
        eid = int(ev["id"])
        t0_exact = dt.datetime.strptime(f"{ev['date']} {ev['utc']}", "%Y/%m/%d %H:%M:%S")
        t0_floor = t0_exact.replace(second=0)
        trunc_sec = t0_exact.second

        g_rel = f"main/all_events/data/event_{eid:02d}/ground_magnetometers/event_{eid:02d}_ground_magnetometers.txt"
        o_rel = f"main/all_events/data/event_{eid:02d}/event_{eid:02d}_OMNI_1MIN.txt"

        g_text = read_member_text(zip_path, raw_dir, g_rel)
        o_text = read_member_text(zip_path, raw_dir, o_rel)

        ack = extract_ack_block(g_text)
        ack_variants.setdefault(ack, []).append(eid)

        g_parsed = parse_supermag_event(g_text, t0_floor)
        o_parsed = parse_omni_1min(o_text, t0_floor)

        audit_totals["total_minute_headers"] += g_parsed["n_minute_headers"]
        audit_totals["total_declared_rows"] += g_parsed["declared_rows"]
        audit_totals["total_actual_rows"] += g_parsed["actual_rows"]
        audit_totals["stnum_mismatches"] += g_parsed["stnum_mismatches"]
        audit_totals["duplicate_rows"] += g_parsed["duplicate_rows"]
        audit_totals["sentinel_999999_hits"] += g_parsed["sentinel_hits"]
        for k, (lo, hi) in g_parsed["ranges"].items():
            if lo < global_ranges[k][0]:
                global_ranges[k][0] = lo
            if hi > global_ranges[k][1]:
                global_ranges[k][1] = hi

        # Station selection inside common window [-35, +25]
        # Completeness = count of minutes where N, E, Z are all finite
        st_cands = []
        for stid, mat in g_parsed["station_data"].items():
            valid_nez = int(np.sum(np.all(np.isfinite(mat[:, :3]), axis=1)))
            if valid_nez >= MIN_COMPLETENESS:
                st_cands.append((stid, valid_nez))
        st_cands.sort(key=lambda x: (-x[1], x[0]))
        selected = st_cands[:MAX_STATIONS]

        row_base = {
            "event_id": eid,
            "date": ev["date"],
            "utc_catalog": ev["utc"],
            "t0_floor_utc": t0_floor.strftime("%Y-%m-%dT%H:%M"),
            "trunc_sec": trunc_sec,
            "kind": ev["kind"],
            "Bz_cat_nT": float(ev["Bz_nT"]),
            "dP_over_P": float(ev["deltaP_over_P"]),
            "g_min_rel": g_parsed["min_rel"],
            "g_max_rel": g_parsed["max_rel"],
            "omni_min_rel": o_parsed["min_rel"],
            "omni_max_rel": o_parsed["max_rel"],
            "n_stations_present": len(g_parsed["station_data"]),
            "n_stations_selected": len(selected),
            "min_selected_completeness": min(c for _, c in selected) if selected else 0,
            "status": "VALID" if len(selected) >= 10 else "EXCLUDED_INCOMPLETE_PRE_WINDOW",
        }

        if len(selected) < 10:
            per_event_rows.append(row_base)
            print(f"  Event {eid:02d}: EXCLUDED ({g_parsed['min_rel']}..{g_parsed['max_rel']} min, selected={len(selected)})", flush=True)
            continue

        M = len(selected)
        stids = [s for s, _ in selected]
        # Stack (61, M, 7) -> diffs (60, M, 3) for rel minutes -34..+25
        raw_cube = np.stack([g_parsed["station_data"][s] for s in stids], axis=1)  # (61, M, 7)
        dB = np.diff(raw_cube[:, :, :3], axis=0)  # (60, M, 3), index 0 = rel -34
        dN = dB[:, :, 0]
        dE = dB[:, :, 1]
        dZ = dB[:, :, 2]

        # Common-mode removed dN: subtract cross-station median at each minute
        cm_med = np.nanmedian(dN, axis=1, keepdims=True)
        dN_cm = dN - cm_med

        # Station coordinates at t0 (rel=0 -> raw_cube index 35)
        t0_idx = 0 - WIN_START  # 35
        mlt_t0 = np.nanmedian(raw_cube[max(0, t0_idx - 2):min(61, t0_idx + 3), :, 3], axis=0)
        # Circular-safe MLT at exact t0 if finite, else nearest valid
        exact_mlt = raw_cube[t0_idx, :, 3]
        mlt_use = np.where(np.isfinite(exact_mlt), exact_mlt, mlt_t0)
        mlat_use = np.nanmedian(raw_cube[:, :, 4], axis=0)

        # Pairwise subgroup masks
        is_aur = mlat_use < 70.0
        is_pol = mlat_use >= 70.0
        mask_aur = np.outer(is_aur, is_aur)
        mask_pol = np.outer(is_pol, is_pol)
        mask_lat_cross = np.outer(is_aur, is_pol) | np.outer(is_pol, is_aur)

        is_day = (mlt_use >= 6.0) & (mlt_use < 18.0)
        is_night = ~is_day
        mask_day = np.outer(is_day, is_day)
        mask_night = np.outer(is_night, is_night)
        mask_sec_cross = np.outer(is_day, is_night) | np.outer(is_night, is_day)

        curves_ev = {k: np.full(len(eval_taus), np.nan, dtype=np.float64) for k in series_keys}
        snap_pre_data = None
        snap_post_data = None

        for t_i, tau in enumerate(eval_taus):
            # Trailing 20 diffs ending at tau: indices in dB (where idx 0 = DIFF_START = -34)
            end_k = int(tau - DIFF_START) + 1  # exclusive
            start_k = end_k - ROLL_LEN         # inclusive (for tau=-15 -> 0..20)
            assert 0 <= start_k and end_k <= dN.shape[0]

            w_dN = dN[start_k:end_k, :]
            w_dN_cm = dN_cm[start_k:end_k, :]
            w_dE = dE[start_k:end_k, :]
            w_dZ = dZ[start_k:end_k, :]
            w_dB = dB[start_k:end_k, :, :]

            # 1. Main dN
            R_n, vp_n = pairwise_corr_matrix(w_dN, MIN_JOINT)
            curves_ev["main_dN_r07"][t_i], n_e07, n_vp = density_from_corr(R_n, vp_n, 0.7)
            curves_ev["dN_r06"][t_i], _, _ = density_from_corr(R_n, vp_n, 0.6)
            curves_ev["dN_r08"][t_i], _, _ = density_from_corr(R_n, vp_n, 0.8)

            # Latitude & MLT sector splits on main dN r>=0.7
            curves_ev["lat_auroral_lt70_r07"][t_i], _, _ = density_from_corr(R_n, vp_n, 0.7, mask_aur)
            curves_ev["lat_polar_ge70_r07"][t_i], _, _ = density_from_corr(R_n, vp_n, 0.7, mask_pol)
            curves_ev["lat_cross_r07"][t_i], _, _ = density_from_corr(R_n, vp_n, 0.7, mask_lat_cross)
            curves_ev["sec_dayside_r07"][t_i], _, _ = density_from_corr(R_n, vp_n, 0.7, mask_day)
            curves_ev["sec_nightside_r07"][t_i], _, _ = density_from_corr(R_n, vp_n, 0.7, mask_night)
            curves_ev["sec_cross_r07"][t_i], _, _ = density_from_corr(R_n, vp_n, 0.7, mask_sec_cross)

            # Save pre-specified first valid event snapshots at tau=-7 (mid of [-10,-5]) and tau=+5 (mid of [+3,+8])
            if not snapshot_saved and tau in (-7, 5):
                iu, ju = np.triu_indices(M, k=1)
                vp_u = vp_n[iu, ju]
                r_u = R_n[iu, ju]
                edges = [
                    [int(iu[k]), int(ju[k]), round(float(r_u[k]), 4)]
                    for k in range(len(iu))
                    if vp_u[k] and r_u[k] >= 0.7
                ]
                snap_obj = {
                    "tau_min": int(tau),
                    "utc": (t0_floor + dt.timedelta(minutes=int(tau))).strftime("%Y-%m-%dT%H:%M"),
                    "window_rel_min": [int(tau - ROLL_LEN + 1), int(tau)],
                    "density_r07": round(float(curves_ev["main_dN_r07"][t_i]), 5),
                    "n_edges_r07": n_e07,
                    "n_valid_pairs": n_vp,
                    "edges": edges,
                }
                if tau == -7:
                    snap_pre_data = snap_obj
                else:
                    snap_post_data = snap_obj

            # 2. Common-mode removed
            R_cm, vp_cm = pairwise_corr_matrix(w_dN_cm, MIN_JOINT)
            curves_ev["cm_removed_r07"][t_i], _, _ = density_from_corr(R_cm, vp_cm, 0.7)
            curves_ev["cm_removed_r06"][t_i], _, _ = density_from_corr(R_cm, vp_cm, 0.6)
            curves_ev["cm_removed_r08"][t_i], _, _ = density_from_corr(R_cm, vp_cm, 0.8)

            # 3. Drop-max-minute (remove row with max cross-station median |dN| inside window)
            med_abs = np.nanmedian(np.abs(w_dN), axis=1)
            drop_r = int(np.nanargmax(med_abs))
            w_drop = np.delete(w_dN, drop_r, axis=0)
            R_d16, vp_d16 = pairwise_corr_matrix(w_drop, MIN_JOINT_DROP1)
            curves_ev["drop_max_min_r07_j16"][t_i], _, _ = density_from_corr(R_d16, vp_d16, 0.7)
            R_d17, vp_d17 = pairwise_corr_matrix(w_drop, MIN_JOINT)
            curves_ev["drop_max_min_r07_j17"][t_i], _, _ = density_from_corr(R_d17, vp_d17, 0.7)

            # 4. 3-component vector NEZ + separate dE & dZ
            R_nez, vp_nez = pairwise_vector_nez_corr(w_dB, MIN_JOINT)
            curves_ev["nez_vec_r07"][t_i], _, _ = density_from_corr(R_nez, vp_nez, 0.7)
            R_e, vp_e = pairwise_corr_matrix(w_dE, MIN_JOINT)
            curves_ev["dE_r07"][t_i], _, _ = density_from_corr(R_e, vp_e, 0.7)
            R_z, vp_z = pairwise_corr_matrix(w_dZ, MIN_JOINT)
            curves_ev["dZ_r07"][t_i], _, _ = density_from_corr(R_z, vp_z, 0.7)

        # 5. Circular-shift surrogate null control (N_SURROGATES independent circular shifts per station)
        # Fast exact computation: circularly shift each station's 60-min dN series independently
        L_diff = dN.shape[0]
        surr_curves = np.empty((N_SURROGATES, len(eval_taus)), dtype=np.float64)
        for s_m in range(N_SURROGATES):
            shifts = rng.integers(0, L_diff, size=M)
            dN_s = np.empty_like(dN)
            for col in range(M):
                dN_s[:, col] = np.roll(dN[:, col], int(shifts[col]))
            for t_i, tau in enumerate(eval_taus):
                end_k = int(tau - DIFF_START) + 1
                start_k = end_k - ROLL_LEN
                R_s, vp_s = pairwise_corr_matrix(dN_s[start_k:end_k, :], MIN_JOINT)
                surr_curves[s_m, t_i], _, _ = density_from_corr(R_s, vp_s, 0.7)
        curves_ev["surr_circ_r07"] = np.nanmean(surr_curves, axis=0)
        surr_pre_m = np.nanmean(surr_curves[:, pre_mask], axis=1)
        surr_post_m = np.nanmean(surr_curves[:, post_mask], axis=1)
        surrogate_all_diffs.append(surr_post_m - surr_pre_m)

        # Save snapshot for pre-specified first valid event (event_01)
        if not snapshot_saved:
            snap_payload = {
                "event_id": eid,
                "date": ev["date"],
                "utc_catalog": ev["utc"],
                "t0_floor_utc": t0_floor.strftime("%Y-%m-%dT%H:%M"),
                "kind": ev["kind"],
                "Bz_cat_nT": float(ev["Bz_nT"]),
                "dP_over_P": float(ev["deltaP_over_P"]),
                "n_stations": M,
                "threshold_r": 0.7,
                "stations": [
                    {
                        "idx": j,
                        "code": stids[j],
                        "mlt_t0": round(float(mlt_use[j]), 4),
                        "mlat": round(float(mlat_use[j]), 4),
                    }
                    for j in range(M)
                ],
                "pre_snapshot": snap_pre_data,
                "post_snapshot": snap_post_data,
            }
            (out_dir / "pulse_snapshot_event01.json").write_text(
                json.dumps(snap_payload, indent=2), encoding="utf-8"
            )
            snapshot_saved = True

        for k in series_keys:
            epoch_curves[k].append(curves_ev[k])
        omni_dynp_list.append(o_parsed["dynp"])
        omni_symh_list.append(o_parsed["symh"])
        omni_bz_list.append(o_parsed["bz"])
        valid_event_kinds.append(ev["kind"])
        valid_event_dp.append(float(ev["deltaP_over_P"]))

        # Per-event summary columns
        for k in ("main_dN_r07", "dN_r06", "dN_r08", "cm_removed_r07", "drop_max_min_r07_j16", "nez_vec_r07", "dE_r07", "dZ_r07", "surr_circ_r07"):
            v_pre = float(np.nanmean(curves_ev[k][pre_mask]))
            v_post = float(np.nanmean(curves_ev[k][post_mask]))
            row_base[f"{k}_pre"] = round(v_pre, 5)
            row_base[f"{k}_post"] = round(v_post, 5)
            row_base[f"{k}_diff"] = round(v_post - v_pre, 5)
        row_base["n_auroral_lt70"] = int(np.sum(is_aur))
        row_base["n_polar_ge70"] = int(np.sum(is_pol))
        row_base["n_dayside"] = int(np.sum(is_day))
        row_base["n_nightside"] = int(np.sum(is_night))
        per_event_rows.append(row_base)
        print(
            f"  Event {eid:02d} ({ev['kind']:3s}, dP/P={ev['deltaP_over_P']:>4s}, M={M:2d}): "
            f"main pre={row_base['main_dN_r07_pre']:.3f} -> post={row_base['main_dN_r07_post']:.3f} "
            f"(diff={row_base['main_dN_r07_diff']:+.3f}) | CM diff={row_base['cm_removed_r07_diff']:+.3f} | "
            f"dropMax diff={row_base['drop_max_min_r07_j16_diff']:+.3f}",
            flush=True,
        )

    # Save verified UTF-8 SuperMAG acknowledgements (without personal contact info)
    assert len(ack_variants) >= 1
    canonical_ack = next(iter(ack_variants.keys()))
    (out_dir / "supermag_acknowledgements.txt").write_text(canonical_ack + "\n", encoding="utf-8")

    # Compute summary table across all metrics + kind subgroups
    summary_rows = []
    boot_rng = np.random.default_rng(RNG_SEED)
    for k in series_keys:
        mat = np.stack(epoch_curves[k], axis=0)  # (E_valid, 41)
        pre_e = np.nanmean(mat[:, pre_mask], axis=1)
        post_e = np.nanmean(mat[:, post_mask], axis=1)
        st = summarize_paired(pre_e, post_e, boot_rng)
        st["metric"] = k
        summary_rows.append(st)

    # Observed minus Circular-Shift Surrogate paired check
    mat_main = np.stack(epoch_curves["main_dN_r07"], axis=0)
    mat_surr = np.stack(epoch_curves["surr_circ_r07"], axis=0)
    obs_diff_e = np.nanmean(mat_main[:, post_mask], axis=1) - np.nanmean(mat_main[:, pre_mask], axis=1)
    surr_diff_e = np.nanmean(mat_surr[:, post_mask], axis=1) - np.nanmean(mat_surr[:, pre_mask], axis=1)
    st_excess = summarize_paired(surr_diff_e, obs_diff_e, boot_rng)
    st_excess["metric"] = "obs_minus_surr_deltaD_r07"
    summary_rows.append(st_excess)

    # Subgroup by event kind (SSC, SI, N/A) for main_dN_r07
    kinds_arr = np.array(valid_event_kinds)
    pre_main_all = np.nanmean(mat_main[:, pre_mask], axis=1)
    post_main_all = np.nanmean(mat_main[:, post_mask], axis=1)
    for knd in ("SSC", "SI", "N/A"):
        km = kinds_arr == knd
        st = summarize_paired(pre_main_all[km], post_main_all[km], boot_rng)
        st["metric"] = f"main_dN_r07_kind_{knd.replace('/', '')}"
        summary_rows.append(st)

    # Surrogate pooled null distribution of event-mean Delta D
    surr_mat = np.stack(surrogate_all_diffs, axis=0)  # (E_valid, N_SURROGATES)
    surr_grand_means = np.mean(surr_mat, axis=0)  # (N_SURROGATES,)
    obs_grand_mean = float(np.mean(obs_diff_e))
    surr_p_emp = float((1 + np.sum(surr_grand_means >= obs_grand_mean)) / (N_SURROGATES + 1))

    # Spearman correlation between dP/P and main Delta D across 36 valid events
    dp_arr = np.array(valid_event_dp, dtype=np.float64)
    def rank_arr(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x)
        r = np.empty_like(x)
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
                j += 1
            r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r
    r_dp = rank_arr(dp_arr)
    r_dd = rank_arr(obs_diff_e)
    spearman_dp_dd = float(np.corrcoef(r_dp, r_dd)[0, 1])

    # Write pulse_summary_metrics.csv
    sum_fields = [
        "metric", "n_events", "pre_mean", "pre_median", "post_mean", "post_median",
        "diff_mean", "diff_boot_ci95_lo", "diff_boot_ci95_hi",
        "diff_median", "diff_med_ci95_lo", "diff_med_ci95_hi", "diff_iqr",
        "n_increased", "pct_increased", "sign_test_p", "wilcoxon_p",
    ]
    with (out_dir / "pulse_summary_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(summary_rows)

    # Write pulse_per_event_results.csv (fill empty keys for excluded event)
    all_ev_fields = list(next(r for r in per_event_rows if r["status"] == "VALID").keys())
    with (out_dir / "pulse_per_event_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_ev_fields, restval="")
        w.writeheader()
        w.writerows(per_event_rows)

    # Write pulse_epoch_curves.csv (-15..+25 min)
    epoch_rows = []
    dynp_mat = np.stack(omni_dynp_list, axis=0)
    symh_mat = np.stack(omni_symh_list, axis=0)
    bz_mat = np.stack(omni_bz_list, axis=0)
    for t_i, tau in enumerate(eval_taus):
        r = {
            "tau_min": int(tau),
            "omni_dynp_median_nPa": round(float(np.nanmedian(dynp_mat[:, t_i])), 4),
            "omni_dynp_p25_nPa": round(float(np.nanpercentile(dynp_mat[:, t_i], 25)), 4),
            "omni_dynp_p75_nPa": round(float(np.nanpercentile(dynp_mat[:, t_i], 75)), 4),
            "omni_symh_median_nT": round(float(np.nanmedian(symh_mat[:, t_i])), 3),
            "omni_bz_median_nT": round(float(np.nanmedian(bz_mat[:, t_i])), 3),
        }
        for k in series_keys:
            vals = np.stack(epoch_curves[k], axis=0)[:, t_i]
            r[f"{k}_mean"] = round(float(np.nanmean(vals)), 5)
            r[f"{k}_median"] = round(float(np.nanmedian(vals)), 5)
            r[f"{k}_p25"] = round(float(np.nanpercentile(vals, 25)), 5)
            r[f"{k}_p75"] = round(float(np.nanpercentile(vals, 75)), 5)
        epoch_rows.append(r)

    with (out_dir / "pulse_epoch_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        w.writeheader()
        w.writerows(epoch_rows)

    # Write pulse_data_audit.json
    audit_payload = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_dataset": {
            "citation": "Vidal-Luengo, S. E., & Moldwin, M. B. (2021), JGR Space Physics, doi:10.1029/2020JA028587",
            "archive_doi": "10.7302/keks-rg16",
            "archive_url": "https://deepblue.lib.umich.edu/data/concern/data_sets/7h149q056",
            "archive_verification": archive_info,
        },
        "acknowledgement_verification": {
            "n_distinct_blocks_across_37_files": len(ack_variants),
            "all_37_files_identical": len(ack_variants) == 1,
            "extracted_file": "supermag_acknowledgements.txt",
            "personal_contact_excluded": True,
        },
        "ground_magnetometer_audit": {
            **audit_totals,
            "component_definition": "SuperMAG daily-baseline-removed local magnetic North (N), East (E), Down (Z) in nT; NOT equivalent to WDC absolute H/X/Y/Z.",
            "value_ranges": {k: [round(lo, 4), round(hi, 4)] for k, (lo, hi) in global_ranges.items()},
        },
        "protocol": {
            "t0_definition": "Catalog UTC floored to containing minute (truncation offset 0-55 s logged per event).",
            "common_window_min": [WIN_START, WIN_END],
            "eval_window_min": [EVAL_START, EVAL_END],
            "rolling_diff_len": ROLL_LEN,
            "min_joint_valid": MIN_JOINT,
            "min_joint_valid_drop1": MIN_JOINT_DROP1,
            "pre_window_min": list(PRE_RANGE),
            "post_window_min": list(POST_RANGE),
            "max_stations_per_event": MAX_STATIONS,
            "min_station_completeness_of_61": MIN_COMPLETENESS,
            "n_valid_events": len(valid_event_kinds),
            "excluded_events": [
                {
                    "event_id": r["event_id"],
                    "t0_floor_utc": r["t0_floor_utc"],
                    "g_rel_span": [r["g_min_rel"], r["g_max_rel"]],
                    "reason": "Upstream Deep Blue SuperMAG file begins at t0-11 min (15:34 UTC vs t0=15:45 UTC), providing zero pre-impact 20-min rolling windows.",
                }
                for r in per_event_rows
                if r["status"] != "VALID"
            ],
            "n_bootstrap": N_BOOT,
            "n_circular_shift_surrogates": N_SURROGATES,
            "rng_seed": RNG_SEED,
        },
        "key_statistics": {
            "observed_main_deltaD_mean": round(obs_grand_mean, 5),
            "surrogate_grand_mean_deltaD": round(float(np.mean(surr_grand_means)), 5),
            "surrogate_grand_ci95": [
                round(float(np.percentile(surr_grand_means, 2.5)), 5),
                round(float(np.percentile(surr_grand_means, 97.5)), 5),
            ],
            "surrogate_empirical_p": round(surr_p_emp, 5),
            "spearman_r_dP_over_P_vs_deltaD": round(spearman_dp_dd, 4),
        },
        "summary_metrics": summary_rows,
    }
    (out_dir / "pulse_data_audit.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    print("\n=== SUMMARY OF PAIRED PRE [-10,-5] vs EARLY POST [+3,+8] ===")
    for r in summary_rows:
        print(
            f"  {r['metric']:26s} | n={r['n_events']:2d} | pre={r['pre_mean']:.3f} -> post={r['post_mean']:.3f} | "
            f"diff={r['diff_mean']:+.4f} [{r['diff_boot_ci95_lo']:+.4f}, {r['diff_boot_ci95_hi']:+.4f}] | "
            f"med={r['diff_median']:+.4f} | inc={r['n_increased']:2d}/{r['n_events']} ({r['pct_increased']:5.1f}%) | "
            f"Wilcoxon p={r['wilcoxon_p']:.2e}"
        )
    print(f"Surrogate grand mean={np.mean(surr_grand_means):+.5f}, empirical p={surr_p_emp:.5f}, Spearman(dP/P, dD)={spearman_dp_dd:+.4f}")


if __name__ == "__main__":
    main()
