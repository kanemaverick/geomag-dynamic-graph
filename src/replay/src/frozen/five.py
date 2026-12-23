"""Extract 2006-2008 station-level 5-min N and bin MLT, before hourly qualification."""
from __future__ import annotations

import json
from datetime import datetime, timezone
import numpy as np
import netCDF4 as nc

from bas import MONTHS, read_month, verify_time_indices, station_keys
from sources import LOG, OUT, NC, require, save_report, sha

HOUR = OUT / "polar.npz"
FIVE = OUT / "polar5.npz"


def verify_month(N, mlt, count, B0, hourly_mlt):
    nstation = N.shape[1]
    x = N.reshape(-1, 12, nstation)
    y = mlt.reshape(x.shape)
    require(np.array_equal(np.isfinite(x), np.isfinite(y)), "unequal N and MLT mask")
    obs = np.isfinite(x).sum(1)
    np.testing.assert_array_equal(obs, count)
    ok = obs >= 8
    require(np.array_equal(np.isfinite(B0), ok) and np.array_equal(np.isfinite(hourly_mlt), ok), "hourly mask")
    avg = np.nansum(x, axis=1)[ok] / obs[ok]
    err_N = np.max(np.abs(avg-B0[ok]))
    angle = np.nansum(np.exp(1j*y*np.pi/12), axis=1)[ok]
    err_mlt = np.max(np.abs(np.angle(angle * np.exp(-1j*hourly_mlt[ok]*np.pi/12))))*12/np.pi
    require(err_N < 1e-9 and err_mlt < 1e-9, "hourly discrepancy")
    return float(err_N), float(err_mlt), int(obs.sum()), int(obs[~ok].sum())


def extract():
    hdigest = sha(HOUR)
    require(hdigest == json.loads((LOG/"interface.json").read_text())["sha256"], "hourly checksum")
    with np.load(HOUR, allow_pickle=False) as h:
        segment = h["time"] >= np.datetime64("2006-01-01")
        codes, hours = h["code"], h["time"][segment]
        counts, north, mlt_h = h["count"][segment], h["B"][segment, :, 0], h["mlt"][segment]
    time = np.arange("2006-01-01T00:00", "2009-01-01T00:00", 5, dtype="datetime64[m]")
    np.testing.assert_array_equal(time[::12], hours.astype("datetime64[m]"))
    shape = (len(time), len(codes))
    N, mlt = np.full(shape, np.nan), np.full(shape, np.nan)
    col = {s: j for j, s in enumerate(codes)}
    tested = []
    i = 0
    nc.set_chunk_cache(2*1024**2, 107, 0.75)
    with nc.Dataset(NC) as ds:
        for ym in MONTHS[-36:]:
            d = read_month(ds, ym)
            tick, _, days = verify_time_indices(ym, d["times"], d["indices"])
            names, sid = station_keys(d["contrib_stations"], tick, ym)
            j = i+days*288
            require(str(time[i].astype("datetime64[M]")).replace("-", "") == ym, ym)
            ids = np.array([col.get(s, -1) for s in names])[sid]
            t = tick - 288
            # No hourly mask here. Same complete-triplet convention as the hourly file.
            keep = (t >= 0) & (t < days*288) & (ids >= 0)
            for k in ("theta", "phi", "r", "longs"):
                keep &= np.isfinite(d[k])
            p = (i + t[keep], ids[keep])
            N[p] = -d["theta"][keep]
            mlt[p] = (d["longs"][keep] % 360)/15
            seg = slice(i//12, j//12)
            tested.append(verify_month(N[i:j], mlt[i:j], counts[seg], north[seg], mlt_h[seg]))
            i = j
            del d, p
            if ym.endswith("12"):
                print(ym, "cumulative 5-min slots", i, flush=True)
    require(i == len(time), "partial extraction")
    arrays = dict(time=time, N=N, mlt=mlt, code=codes)
    tmp = FIVE.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    with np.load(tmp, allow_pickle=False) as saved:
        for k, val in arrays.items():
            require(np.array_equal(saved[k], val, equal_nan=val.dtype.kind == "f"), "reload " + k)
    tmp.replace(FIVE)
    info = dict(verified_utc=datetime.now(timezone.utc).isoformat(), sha256=sha(FIVE), bytes=FIVE.stat().st_size,
                hourly_sha256=hdigest, first_utc=str(time[0]), last_utc=str(time[-1]),
                time_reference="UTC 5-minute interval start (BAS label minus 2 min)",
                arrays={k: dict(dtype=str(v.dtype), shape=list(v.shape)) for k, v in arrays.items()},
                N="nT, -theta, QD bin equivalent", mlt="hours, QD bin centroid longitude / 15",
                station_hours_tested=int(counts.size), exact_counts_and_masks=True,
                valid_slots=sum(x[2] for x in tested), included_below_hour_threshold=sum(x[3] for x in tested),
                max_hourly_N_error_nT=max(x[0] for x in tested), max_hourly_mlt_error_h=max(x[1] for x in tested))
    save_report("interface5.json", info)
    print(info)


if __name__ == "__main__":
    extract()
