"""Data loading, provenance hashing, alignment verification, and causal spot-checks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


EXPECTED_N_TIMES = 113_976
EXPECTED_N_STATIONS = 68
REQUIRED_NPZ_KEYS = (
    "time",
    "codes",
    "lat",
    "lon",
    "mlat",
    "mlon",
    "B",
    "dst",
    "bz",
    "speed",
    "density",
    "pressure",
)
REQUIRED_FF_COLS = (
    "t_idx",
    "time_start_utc",
    "time_end_utc",
    "raw_t70_n_active",
    "raw_dh_rms_median",
    "raw_dh_abs_mean",
    "raw_cm_evr",
    "raw_t70_edge_density",
    "raw_t70_cross_lat_norm_density",
    "raw_t70_global_transitivity",
    "raw_t70_mean_clustering",
    "raw_t70_lcc_fraction",
    "cmrcos_t70_edge_density",
)


@dataclass(frozen=True)
class LoadedInputs:
    """Verified, aligned raw hourly_qc.npz arrays and causal physics forecast features."""

    time: np.ndarray  # (T,) datetime64[h], interval start [t, t+1h)
    time_end: np.ndarray  # (T,) datetime64[h], causal publication time t+1h
    codes: np.ndarray  # (N,) str
    mlat: np.ndarray  # (N,) float64
    dst: np.ndarray  # (T,) float64, nT
    bz: np.ndarray  # (T,) float64, nT
    speed: np.ndarray  # (T,) float64, km/s
    density: np.ndarray  # (T,) float64, cm^-3
    pressure: np.ndarray  # (T,) float64, nPa
    forecast_features: pd.DataFrame  # (T, 13) strictly causal physics features
    input_audit: dict[str, Any]


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_and_verify_inputs(
    npz_path: Path,
    forecast_features_path: Path,
    *,
    load_B: bool = False,
) -> tuple[LoadedInputs, np.ndarray | None]:
    """Load hourly_qc.npz (allow_pickle=False) and forecast_features.csv.gz with full integrity checks.

    By default `load_B=False` avoids keeping the 186 MB B(T,N,3) array in RAM during modeling,
    while still verifying its shape, dtype, and station count from the archive.
    """
    npz_path = Path(npz_path)
    forecast_features_path = Path(forecast_features_path)

    if not npz_path.exists():
        raise FileNotFoundError(f"Missing official QC dataset: {npz_path.name}")
    if not forecast_features_path.exists():
        raise FileNotFoundError(f"Missing causal physics features: {forecast_features_path.name}")

    npz_sha = sha256_file(npz_path)
    npz_bytes = npz_path.stat().st_size
    ff_sha = sha256_file(forecast_features_path)
    ff_bytes = forecast_features_path.stat().st_size

    with np.load(npz_path, allow_pickle=False) as d:
        keys = tuple(d.keys())
        missing_keys = [k for k in REQUIRED_NPZ_KEYS if k not in keys]
        if missing_keys:
            raise ValueError(f"hourly_qc.npz missing required keys: {missing_keys}")

        time = np.asarray(d["time"])
        codes = np.asarray(d["codes"])
        mlat = np.asarray(d["mlat"], dtype=np.float64)
        dst = np.asarray(d["dst"], dtype=np.float64)
        bz = np.asarray(d["bz"], dtype=np.float64)
        speed = np.asarray(d["speed"], dtype=np.float64)
        density = np.asarray(d["density"], dtype=np.float64)
        pressure = np.asarray(d["pressure"], dtype=np.float64)

        b_arr_full = d["B"]
        b_shape = tuple(int(x) for x in b_arr_full.shape)
        b_dtype = str(b_arr_full.dtype)
        B_out = np.asarray(b_arr_full, dtype=np.float64) if load_B else None
        del b_arr_full

    n_times = int(time.shape[0])
    n_stations = int(codes.shape[0])

    # 1. Verify dimensions and strict 1-hour UTC continuity
    if n_times != EXPECTED_N_TIMES:
        raise ValueError(f"Expected {EXPECTED_N_TIMES} hourly steps, got {n_times}")
    if n_stations != EXPECTED_N_STATIONS:
        raise ValueError(f"Expected {EXPECTED_N_STATIONS} stations, got {n_stations}")
    if b_shape != (n_times, n_stations, 3):
        raise ValueError(f"Expected B shape {(n_times, n_stations, 3)}, got {b_shape}")
    if time.dtype != np.dtype("datetime64[h]"):
        raise ValueError(f"Expected time dtype datetime64[h], got {time.dtype}")

    diffs = np.diff(time)
    if not bool(np.all(diffs == np.timedelta64(1, "h"))):
        raise ValueError("Time axis is not strictly continuous 1-hour UTC!")
    if str(time[0]) != "2012-01-01T00" or str(time[-1]) != "2024-12-31T23":
        raise ValueError(f"Unexpected time range: {time[0]} .. {time[-1]}")

    time_end = time + np.timedelta64(1, "h")

    # 2. Verify physical units / sanity bounds
    for name, arr, lo, hi in (
        ("dst", dst, -1000.0, 200.0),
        ("bz", bz, -200.0, 200.0),
        ("speed", speed, 100.0, 3000.0),
        ("density", density, 0.0, 500.0),
        ("pressure", pressure, 0.0, 300.0),
    ):
        fin = arr[np.isfinite(arr)]
        if fin.size == 0 or float(fin.min()) < lo or float(fin.max()) > hi:
            raise ValueError(
                f"Variable {name} out of expected physical bounds [{lo}, {hi}]: "
                f"min={fin.min() if fin.size else 'empty'}, max={fin.max() if fin.size else 'empty'}"
            )

    # 3. Load and strictly verify causal forecast_features.csv.gz alignment
    ff = pd.read_csv(forecast_features_path)
    missing_cols = [c for c in REQUIRED_FF_COLS if c not in ff.columns]
    if missing_cols:
        raise ValueError(f"forecast_features.csv.gz missing required columns: {missing_cols}")
    if len(ff) != n_times:
        raise ValueError(f"forecast_features row count {len(ff)} != {n_times}")

    t_idx = ff["t_idx"].to_numpy(dtype=np.int64)
    if not np.array_equal(t_idx, np.arange(n_times, dtype=np.int64)):
        raise ValueError("forecast_features t_idx does not match 0..T-1 exactly")

    ff_start = pd.to_datetime(ff["time_start_utc"], utc=True).to_numpy(dtype="datetime64[h]")
    ff_end = pd.to_datetime(ff["time_end_utc"], utc=True).to_numpy(dtype="datetime64[h]")
    if not np.array_equal(ff_start, time):
        raise ValueError("forecast_features time_start_utc does not match hourly_qc.npz time exactly")
    if not np.array_equal(ff_end, time_end):
        raise ValueError("forecast_features time_end_utc does not match time + 1h exactly")

    # Verify boundedness of normalized topology metrics
    for col in (
        "raw_t70_edge_density",
        "raw_t70_cross_lat_norm_density",
        "raw_t70_global_transitivity",
        "raw_t70_lcc_fraction",
        "cmrcos_t70_edge_density",
    ):
        vals = ff[col].to_numpy(dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        if fin.size == 0 or float(fin.min()) < -1e-9 or float(fin.max()) > 1.0 + 1e-9:
            raise ValueError(f"Topology column {col} outside [0, 1]: [{fin.min()}, {fin.max()}]")

    input_audit: dict[str, Any] = {
        "hourly_qc_npz": {
            "logical_path": "study/data/hourly_qc.npz",
            "sha256": npz_sha,
            "size_bytes": int(npz_bytes),
            "n_times": n_times,
            "n_stations": n_stations,
            "B_shape": list(b_shape),
            "B_dtype": b_dtype,
            "time_start_utc_first": str(time[0]),
            "time_start_utc_last": str(time[-1]),
            "time_end_utc_first": str(time_end[0]),
            "time_end_utc_last": str(time_end[-1]),
            "hourly_continuous_1h": True,
            "units": {
                "dst": "nT (Kyoto WDC via NASA OMNI2, interval [t, t+1h) published at t+1h)",
                "bz": "nT (GSM, NASA OMNI2, interval [t, t+1h) published at t+1h)",
                "speed": "km/s (NASA OMNI2, interval [t, t+1h) published at t+1h)",
                "density": "cm^-3 (proton density, NASA OMNI2, interval [t, t+1h) published at t+1h)",
                "pressure": "nPa (flow dynamic pressure, NASA OMNI2, interval [t, t+1h) published at t+1h)",
                "B": "nT (X, Y, Z components at 68 WDC Edinburgh stations, excluding Dst stations HER/HON/KAK/SJG)",
            },
        },
        "forecast_features_csv_gz": {
            "logical_path": "evidence/physics/forecast_features.csv.gz",
            "sha256": ff_sha,
            "size_bytes": int(ff_bytes),
            "n_rows": int(len(ff)),
            "columns": list(ff.columns),
            "aligned_to_hourly_qc_time": True,
            "causal_convention": (
                "Rolling 12h dH[t-11..t] from 13 complete hourly H=sqrt(X^2+Y^2) samples H[t-12..t], "
                "zero retrospective step masks, zero future data, zero labels; publishable at time_end_utc = time[t] + 1h."
            ),
        },
    }

    loaded = LoadedInputs(
        time=time,
        time_end=time_end,
        codes=codes,
        mlat=mlat,
        dst=dst,
        bz=bz,
        speed=speed,
        density=density,
        pressure=pressure,
        forecast_features=ff,
        input_audit=input_audit,
    )
    return loaded, B_out


def recompute_causal_network_at_hour(
    B: np.ndarray,
    mlat: np.ndarray,
    t: int,
    *,
    window: int = 12,
    min_common: int = 10,
    threshold: float = 0.7,
    var_eps: float = 1e-12,
) -> dict[str, float]:
    """Independently recompute causal network features at hour t directly from B[t-window : t+1].

    Uses ONLY B[t - window .. t] (13 hourly samples -> 12 dH differences) and mlat,
    allowing strict verification that forecast_features.csv.gz uses zero future information.
    """
    if t < window:
        return {k: np.nan for k in REQUIRED_FF_COLS[3:]}

    # Strictly causal slice: only indices <= t
    B_slice = B[t - window : t + 1, :, :]  # (13, N, 3)
    X = B_slice[:, :, 0]
    Y = B_slice[:, :, 1]
    H = np.where(np.isfinite(X) & np.isfinite(Y), np.hypot(X, Y), np.nan)
    dH_raw = np.diff(H, axis=0)  # (12, N)

    # CMR-coslat per hour independently (strictly causal)
    dH_cos = np.full_like(dH_raw, np.nan)
    cos_mlat = np.cos(np.deg2rad(mlat))
    for s in range(window):
        row = dH_raw[s]
        ok = np.isfinite(row) & np.isfinite(cos_mlat)
        if int(ok.sum()) >= 4:
            A_mat = np.column_stack([np.ones(int(ok.sum())), cos_mlat[ok]])
            beta, _, _, _ = np.linalg.lstsq(A_mat, row[ok], rcond=None)
            dH_cos[s, ok] = row[ok] - A_mat @ beta

    def _topo(win_dH: np.ndarray) -> dict[str, float]:
        fin = np.isfinite(win_dH)
        cnt = fin.sum(axis=0)
        safe = np.where(fin, win_dH, 0.0)
        means = np.where(cnt > 0, safe.sum(axis=0) / np.maximum(cnt, 1), 0.0)
        xc = np.where(fin, win_dH - means[None, :], 0.0)
        vars_own = np.where(cnt > 0, (xc * xc).sum(axis=0) / np.maximum(cnt, 1), 0.0)
        act_idx = np.flatnonzero((cnt >= min_common) & (vars_own > var_eps))
        n_act = act_idx.size
        if n_act < 2:
            return {
                "n_active": float(n_act),
                "dh_rms_median": np.nan,
                "dh_abs_mean": np.nan,
                "cm_evr": np.nan,
                "edge_density": np.nan,
                "cross_lat_norm_density": np.nan,
                "global_transitivity": np.nan,
                "lcc_fraction": np.nan,
            }

        W = win_dH[:, act_idx]
        M = fin[:, act_idx]
        Xc = xc[:, act_idx]
        Mf = M.astype(np.float64)

        dh_rms_median = float(np.median(np.sqrt(vars_own[act_idx])))
        dh_abs_mean = float(np.mean(np.where(M, np.abs(W), 0.0).sum(axis=0) / cnt[act_idx]))

        row_cnt = M.sum(axis=1)
        row_ok = row_cnt >= 2
        if int(row_ok.sum()) >= min_common:
            sm = np.where(M[row_ok], W[row_ok], 0.0).sum(axis=1) / row_cnt[row_ok]
            mean_var = float(np.mean(vars_own[act_idx]))
            cm_evr = float(np.var(sm)) / mean_var if mean_var > var_eps else np.nan
        else:
            cm_evr = np.nan

        n_ij = np.rint(Mf.T @ Mf)
        Sx = Xc.T @ Mf
        Sxx = (Xc * Xc).T @ Mf
        Sxy = Xc.T @ Xc
        enough = n_ij >= min_common
        sn = np.where(enough, n_ij, 1.0)
        ssx = Sxx - (Sx * Sx) / sn
        ssy = ssx.T
        sxy = Sxy - (Sx * Sx.T) / sn
        valid = enough & ((ssx / sn) > var_eps) & ((ssy / sn) > var_eps)
        np.fill_diagonal(valid, False)
        corr = np.where(valid, np.clip(sxy / np.sqrt(np.maximum(ssx * ssy, 1e-300)), -1.0, 1.0), np.nan)

        adj = (valid & (corr >= threshold)).astype(np.int64)
        iu, ju = np.triu_indices(n_act, k=1)
        n_poss = int(valid[iu, ju].sum())
        n_edges = int(adj[iu, ju].sum())
        edge_density = float(n_edges / n_poss) if n_poss > 0 else np.nan

        abs_mlat = np.abs(mlat[act_idx])
        is_high = abs_mlat >= 60.0
        is_low = abs_mlat < 40.0
        hl_pair = (is_high[iu] & is_low[ju]) | (is_low[iu] & is_high[ju])
        n_poss_hl = int((valid[iu, ju] & hl_pair).sum())
        n_edges_hl = int((adj[iu, ju].astype(bool) & hl_pair).sum())
        cross_lat_norm_density = float(n_edges_hl / n_poss_hl) if n_poss_hl > 0 else np.nan

        deg = adj.sum(axis=1)
        wedges = int(np.sum(deg * (deg - 1) // 2))
        if n_act >= 3:
            a3 = adj @ adj @ adj
            triangles_3x = int(np.trace(a3) // 2)
            global_transitivity = float(triangles_3x / wedges) if wedges > 0 else 0.0
        else:
            global_transitivity = np.nan

        # Connected components via BFS
        visited = np.zeros(n_act, dtype=bool)
        max_cc = 0
        for start in range(n_act):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            sz = 0
            while stack:
                u = stack.pop()
                sz += 1
                for v in np.flatnonzero(adj[u]):
                    if not visited[v]:
                        visited[v] = True
                        stack.append(int(v))
            if sz > max_cc:
                max_cc = sz
        lcc_fraction = float(max_cc / n_act)

        return {
            "n_active": float(n_act),
            "dh_rms_median": dh_rms_median,
            "dh_abs_mean": dh_abs_mean,
            "cm_evr": cm_evr,
            "edge_density": edge_density,
            "cross_lat_norm_density": cross_lat_norm_density,
            "global_transitivity": global_transitivity,
            "lcc_fraction": lcc_fraction,
        }

    raw_m = _topo(dH_raw)
    cos_m = _topo(dH_cos)
    return {
        "raw_t70_n_active": raw_m["n_active"],
        "raw_dh_rms_median": raw_m["dh_rms_median"],
        "raw_dh_abs_mean": raw_m["dh_abs_mean"],
        "raw_cm_evr": raw_m["cm_evr"],
        "raw_t70_edge_density": raw_m["edge_density"],
        "raw_t70_cross_lat_norm_density": raw_m["cross_lat_norm_density"],
        "raw_t70_global_transitivity": raw_m["global_transitivity"],
        "raw_t70_lcc_fraction": raw_m["lcc_fraction"],
        "cmrcos_t70_edge_density": cos_m["edge_density"],
    }
