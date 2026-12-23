"""Strict data loader and causal preprocessing for the shared hourly.npz interface."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

REQUIRED_KEYS = (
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


@dataclass(frozen=True)
class HourlyDataset:
    """Validated hourly geomagnetic observatory and solar-wind dataset."""

    time: np.ndarray  # (T,) datetime64[h], UTC continuous interval start
    codes: np.ndarray  # (N,) unicode station codes
    lat: np.ndarray  # (N,) geographic latitude (deg)
    lon: np.ndarray  # (N,) geographic longitude (deg)
    mlat: np.ndarray  # (N,) magnetic latitude (deg)
    mlon: np.ndarray  # (N,) magnetic longitude (deg)
    B: np.ndarray  # (T, N, 3) absolute field X (N), Y (E), Z (D) in nT
    dst: np.ndarray  # (T,) nT
    bz: np.ndarray  # (T,) GSM nT
    speed: np.ndarray  # (T,) km/s
    density: np.ndarray  # (T,) cm^-3
    pressure: np.ndarray  # (T,) nPa
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def n_times(self) -> int:
        return int(self.time.shape[0])

    @property
    def n_stations(self) -> int:
        return int(self.codes.shape[0])


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_hourly_npz(path: str | Path) -> HourlyDataset:
    """Load and validate study/data/hourly.npz strictly with allow_pickle=False."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Shared dataset not found: {p}")

    sha256 = compute_file_sha256(p)
    size_bytes = p.stat().st_size

    with np.load(p, allow_pickle=False) as z:
        keys = set(z.files)
        missing = [k for k in REQUIRED_KEYS if k not in keys]
        if missing:
            raise ValueError(f"hourly.npz missing required keys: {missing}")

        time = np.asarray(z["time"])
        if not np.issubdtype(time.dtype, np.datetime64):
            raise TypeError(f"'time' must be datetime64, got {time.dtype}")
        time = time.astype("datetime64[h]")
        if time.ndim != 1 or time.size < 2:
            raise ValueError(f"'time' must be 1D with length >= 2, got shape {time.shape}")

        diffs = np.diff(time)
        if not np.all(diffs == np.timedelta64(1, "h")):
            bad = int(np.sum(diffs != np.timedelta64(1, "h")))
            raise ValueError(
                f"'time' must be a strictly continuous UTC hourly grid; found {bad} non-1h steps"
            )

        codes = np.asarray(z["codes"])
        if codes.ndim != 1 or not np.issubdtype(codes.dtype, np.str_):
            if codes.ndim == 1 and np.issubdtype(codes.dtype, np.bytes_):
                codes = codes.astype(str)
            else:
                raise TypeError(f"'codes' must be 1D unicode array, got {codes.dtype} {codes.shape}")

        n_t = time.shape[0]
        n_s = codes.shape[0]

        lat = np.asarray(z["lat"], dtype=np.float64)
        lon = np.asarray(z["lon"], dtype=np.float64)
        mlat = np.asarray(z["mlat"], dtype=np.float64)
        mlon = np.asarray(z["mlon"], dtype=np.float64)
        for name, arr in (("lat", lat), ("lon", lon), ("mlat", mlat), ("mlon", mlon)):
            if arr.shape != (n_s,):
                raise ValueError(f"'{name}' shape {arr.shape} != expected ({n_s},)")

        B = np.asarray(z["B"], dtype=np.float64)
        if B.shape != (n_t, n_s, 3):
            raise ValueError(f"'B' shape {B.shape} != expected ({n_t}, {n_s}, 3)")

        series: dict[str, np.ndarray] = {}
        for name in ("dst", "bz", "speed", "density", "pressure"):
            arr = np.asarray(z[name], dtype=np.float64)
            if arr.shape != (n_t,):
                raise ValueError(f"'{name}' shape {arr.shape} != expected ({n_t},)")
            series[name] = arr

        metadata: dict[str, str] = {
            "source_file": str(p),
            "sha256": sha256,
            "size_bytes": str(size_bytes),
            "time_start": str(time[0]),
            "time_end": str(time[-1]),
            "n_times": str(n_t),
            "n_stations": str(n_s),
        }
        for extra_k in sorted(keys - set(REQUIRED_KEYS)):
            arr = z[extra_k]
            if arr.ndim == 0 or arr.size <= 16:
                metadata[f"npz_{extra_k}"] = str(arr.tolist())
            else:
                metadata[f"npz_{extra_k}_shape"] = f"{arr.shape}:{arr.dtype}"

    return HourlyDataset(
        time=time,
        codes=codes,
        lat=lat,
        lon=lon,
        mlat=mlat,
        mlon=mlon,
        B=B,
        dst=series["dst"],
        bz=series["bz"],
        speed=series["speed"],
        density=series["density"],
        pressure=series["pressure"],
        metadata=metadata,
    )


def compute_horizontal_H(B: np.ndarray) -> np.ndarray:
    """Compute horizontal geomagnetic field magnitude H = sqrt(X^2 + Y^2).

    Preserves NaN whenever either X or Y is missing.
    """
    if B.ndim != 3 or B.shape[2] != 3:
        raise ValueError(f"Expected B with shape (T, N, 3), got {B.shape}")
    X = B[:, :, 0]
    Y = B[:, :, 1]
    H = np.hypot(X, Y)
    invalid = ~(np.isfinite(X) & np.isfinite(Y))
    H[invalid] = np.nan
    return H


def compute_hourly_diff(H: np.ndarray) -> np.ndarray:
    """Compute strictly causal 1-hour backward difference dH[t] = H[t] - H[t-1].

    Operates directly on the continuous hourly grid without dropping NaNs.
    dH[0] is always NaN; if either H[t] or H[t-1] is NaN, dH[t] is NaN.
    """
    if H.ndim != 2:
        raise ValueError(f"Expected H with shape (T, N), got {H.shape}")
    dH = np.full_like(H, np.nan, dtype=np.float64)
    dH[1:] = H[1:] - H[:-1]
    return dH


def apply_common_mode_removal(
    dH: np.ndarray,
    mlat: np.ndarray | None = None,
    mode: Literal["mean", "coslat"] = "mean",
    min_stations: int = 3,
) -> np.ndarray:
    """Remove instantaneous spatial common mode cross-sectionally at each hour t.

    Strictly causal: hour t depends ONLY on stations observed at hour t.
    - mode="mean": subtracts the instantaneous spatial mean across valid stations at hour t.
    - mode="coslat": regresses dH[t, :] on [1, cos(radians(mlat))] across valid stations at hour t,
      removing both uniform global shifts and symmetric dipole ring-current cos(MLAT) projections.
    """
    if dH.ndim != 2:
        raise ValueError(f"Expected dH with shape (T, N), got {dH.shape}")
    n_t, n_s = dH.shape
    out = np.full_like(dH, np.nan, dtype=np.float64)

    if mode == "mean":
        valid = np.isfinite(dH)
        counts = valid.sum(axis=1)
        safe_dH = np.where(valid, dH, 0.0)
        ok_rows = counts >= min_stations
        row_means = np.zeros(n_t, dtype=np.float64)
        row_means[ok_rows] = safe_dH[ok_rows].sum(axis=1) / counts[ok_rows]
        out[ok_rows] = np.where(valid[ok_rows], dH[ok_rows] - row_means[ok_rows, None], np.nan)
        return out

    if mode == "coslat":
        if mlat is None or mlat.shape != (n_s,):
            raise ValueError("mlat of shape (N,) is required for mode='coslat'")
        cos_mlat = np.cos(np.deg2rad(mlat))
        mlat_ok = np.isfinite(cos_mlat)
        min_req = max(min_stations, 4)
        for t in range(n_t):
            v = np.isfinite(dH[t]) & mlat_ok
            if int(v.sum()) < min_req:
                continue
            y = dH[t, v]
            x = cos_mlat[v]
            # Check non-degenerate cos(mlat) spread
            if np.std(x) < 1e-6:
                out[t, v] = y - np.mean(y)
            else:
                A = np.column_stack([np.ones_like(x), x])
                coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
                out[t, v] = y - (A @ coef)
        return out

    raise ValueError(f"Unsupported common-mode removal mode: {mode!r}")


def compute_solar_wind_derived(
    bz: np.ndarray,
    speed: np.ndarray,
    dst: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly causal solar-wind and Dst trend diagnostics on the continuous hourly grid."""
    n_t = dst.shape[0]
    bs = np.where(np.isfinite(bz), np.maximum(0.0, -bz), np.nan)
    # Dawn-dusk merging electric field proxy Ey = V (km/s) * Bs (nT) * 1e-3 (mV/m)
    ey = np.where(np.isfinite(speed) & np.isfinite(bs), speed * bs * 1e-3, np.nan)

    ddst_1h = np.full(n_t, np.nan, dtype=np.float64)
    ddst_1h[1:] = dst[1:] - dst[:-1]

    ddst_2h = np.full(n_t, np.nan, dtype=np.float64)
    if n_t > 2:
        ddst_2h[2:] = dst[2:] - dst[:-2]

    ddst_3h = np.full(n_t, np.nan, dtype=np.float64)
    if n_t > 3:
        ddst_3h[3:] = dst[3:] - dst[:-3]

    ddst_6h = np.full(n_t, np.nan, dtype=np.float64)
    if n_t > 6:
        ddst_6h[6:] = dst[6:] - dst[:-6]

    return {
        "bs": bs,
        "ey": ey,
        "ddst_1h": ddst_1h,
        "ddst_2h": ddst_2h,
        "ddst_3h": ddst_3h,
        "ddst_6h": ddst_6h,
    }
