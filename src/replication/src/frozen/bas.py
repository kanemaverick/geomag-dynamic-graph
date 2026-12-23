"""Read only BAS pre-EOF observations and their row metadata, one month at a time."""
from __future__ import annotations

import calendar
from datetime import date, timedelta
from hashlib import sha256
import re
import numpy as np

from sources import require, save_report, YEARS

N_BINS = 559
MIN_COUNT = 8
AE_CODES = set("ABK DIK CCS TIK CWE PBK BRW CMO YKC FCC GWR PBQ SNK NAQ LRV".split())
DST_CODES = set("HER HON KAK SJG".split())
MONTHS = [f"{y}{m:02d}" for y in YEARS for m in range(1, 13)]
SPLITS = {"train": range(1997, 2005), "val": range(2005, 2006), "test": range(2006, 2009)}


def fields(ym):
    return {key: f"filled_bin_data_{ym}_{key}" if key in ("r", "theta", "phi")
            else f"filled_bin_{key}_{ym}" for key in
            ("r", "theta", "phi", "contrib_stations", "colats", "longs", "times", "indices")}


def check_schema(ds):
    expected = {v for ym in MONTHS for v in fields(ym).values()}
    require(set(ds.variables) == expected, f"NetCDF variables mismatch {sorted(set(ds.variables)^expected)[:12]}")
    schema = dict(format=ds.data_model, n_variables=len(ds.variables),
                  first=MONTHS[0], last=MONTHS[-1], months=len(MONTHS), fields={})
    for ym in MONTHS:
        nrows = ds.variables[fields(ym)["r"]].shape[-1]
        for key, name in fields(ym).items():
            v = ds.variables[name]
            cols = {"contrib_stations": 3, "times": 6}.get(key, 1)
            require(v.shape == (cols, nrows), f"{name} shape {v.shape}")
            require(v.dtype == np.dtype("S1" if cols == 3 else "float64"), f"{name} dtype {v.dtype}")
            if ym == MONTHS[0]:
                schema["fields"][key] = dict(dims=list(v.dimensions), dtype=str(v.dtype),
                                             shape=list(v.shape), attrs={a: str(v.getncattr(a)) for a in v.ncattrs()})
    save_report("bas_schema.json", schema)
    print("Schema", ds.data_model, len(ds.variables), "variables", flush=True)


def read_month(ds, ym):
    # Dimensions seen in Python are (columns, rows), including char[3, rows].
    result = {}
    for key, name in fields(ym).items():
        v = ds.variables[name]
        data = v[:]
        if key == "contrib_stations":
            require(not np.ma.is_masked(data), name + " masked code")
            result[key] = np.ascontiguousarray(data.data.T).view("S3").ravel()
        else:
            result[key] = np.ma.filled(data, np.nan).T.squeeze()
    return result


def verify_time_indices(ym, times, indices):
    year, month = int(ym[:4]), int(ym[4:])
    days = calendar.monthrange(year, month)[1]
    start = date(year, month, 1)
    dates = np.asarray([(d.year, d.month, d.day)
                        for d in (start + timedelta(days=i) for i in range(-1, days+1))])
    require(np.isfinite(indices).all() and np.all(indices == np.floor(indices))
            and indices.min() >= 1 and np.all(indices[1:] > indices[:-1]), ym + " invalid/same bin & time")
    tick, cell = np.divmod(indices.astype(np.int64) - 1, N_BINS)
    day, subday = np.divmod(tick, 288)
    require(day.max() < days+2, ym + " timestamp outside padded month")
    require(np.array_equal(times[:, :3], dates[day]) and np.array_equal(times[:, 3], subday // 12)
            and np.array_equal(times[:, 4], (subday % 12)*5+2) and np.all(times[:, 5] == 0),
            ym + " date or 5-min slot inconsistent with indices")
    return tick, cell, days


def station_keys(codes, tick, ym):
    names, sid = np.unique(codes, return_inverse=True)
    names = [s.decode("ascii") for s in names]
    require(all(re.fullmatch("[A-Z0-9]{3}", s) for s in names), ym + " malformed station")
    # Every station contributes at most once per distinct 5-minute epoch.
    freq = np.bincount(tick*len(names) + sid)
    require(freq.max() == 1, f"{ym} station in multiple bins at the same time: {(freq > 1).sum()}")
    return names, sid


def check_grid(grid, cell, colat, lon, ym):
    require(np.all((colat >= 0) & (colat <= 90)) and np.all((lon >= 0) & (lon < 360)),
            ym + " invalid bin coordinates")
    # A spatial index always denotes the same pair of coordinates, across all months.
    for k, vals in enumerate((colat, lon)):
        arr = grid[k]
        seen = np.isfinite(arr)
        missing = ~seen[cell]
        arr[cell[missing]] = vals[missing]
        require(np.array_equal(arr[cell], vals), ym + " inconsistent spatial ID")


def overlap_hash(data, tick, cell, start):
    # Compare adjacent files on both shared dates. Rebase local indices before hashing.
    lo, hi = np.searchsorted(tick, [start, start + 576])
    h = sha256()
    h.update((tick[lo:hi] - start).tobytes())
    h.update(cell[lo:hi].tobytes())
    for k in sorted(set(data)-{"indices"}):
        h.update(data[k][lo:hi].tobytes())
    return int(hi-lo), h.hexdigest()


def aggregate(h, s, b, lon, n, hours):
    """Arithmetic triplet means and circular MLT means from the exact same slots."""
    key = h*n + s
    groups = n*hours
    count = np.bincount(key, minlength=groups)
    require(np.all(count <= 12), "more than 12 valid slots")
    good = count >= MIN_COUNT

    def means(x):
        total = np.bincount(key, weights=x, minlength=groups)
        return np.divide(total, count, out=np.full(groups, np.nan), where=good)

    B = np.stack([means(x) for x in b], axis=-1)
    radians = np.deg2rad(lon)
    cs, sn = means(np.cos(radians)), means(np.sin(radians))
    require(np.all(np.hypot(cs[good], sn[good]) > 1e-8), "undefined hourly MLT")
    mlt = np.mod(np.arctan2(sn, cs) * 12/np.pi, 24) % 24
    return (count.astype(np.uint8).reshape(hours, n), B.reshape(hours, n, 3),
            mlt.reshape(hours, n), good[key])


def station_stats(used, cell, sid, lon, tick, n):
    # Restricted to complete slots of qualified hours within the training split.
    i = sid[used]
    counts = np.bincount(i*N_BINS + cell[used], minlength=n*N_BINS).reshape(n, N_BINS)
    diff = np.deg2rad(lon[used] - (tick[used] % 288 * 5 + 2) / 4)
    real = np.bincount(i, weights=np.cos(diff), minlength=n)
    imag = np.bincount(i, weights=np.sin(diff), minlength=n)
    return counts, real + 1j*imag


def process_month(ds, ym, grid, votes, angles, prev):
    data = read_month(ds, ym)
    tick, cell, days = verify_time_indices(ym, data["times"], data["indices"])
    names, sid = station_keys(data["contrib_stations"], tick, ym)
    check_grid(grid, cell, data["colats"], data["longs"], ym)
    first = overlap_hash(data, tick, cell, 0)
    last = overlap_hash(data, tick, cell, days*288)
    rows = len(sid)
    ok = (tick >= 288) & (tick < (days+1)*288)
    triplet = [-data["theta"], data["phi"], -data["r"]]
    complete = np.logical_and.reduce([np.isfinite(x) for x in triplet])
    keep = ok & complete
    hour = tick[keep]//12 - 24
    sid2 = sid[keep]
    n = len(names)
    count, B, mlt, used = aggregate(hour, sid2, [x[keep] for x in triplet],
                                   data["longs"][keep], n, days*24)
    if int(ym[:4]) in SPLITS["train"]:
        hist, vec = station_stats(used, cell[keep], sid2, data["longs"][keep], tick[keep], n)
        for s, v, a in zip(names, hist, vec):
            votes[s] += v
            angles[s] += a
    require(int(count.sum()) == int(keep.sum()), ym + " discarded or double-counted slots")
    stats = dict(month=ym, padded_rows=rows, prior_rows=int((tick < 288).sum()),
                 following_rows=int((tick >= (days+1)*288).sum()), month_rows=int(ok.sum()),
                 invalid_triplets=int((ok & ~complete).sum()), padded_invalid=int((~complete).sum()),
                 distinct_slots=int(np.count_nonzero(np.bincount(tick[ok]))), stations_padded=n,
                 stations_month=np.count_nonzero(count.any(0)), qualifying_hours_all=(count >= MIN_COUNT).sum(),
                 first_overlap_rows=first[0], last_overlap_rows=last[0],
                 first_overlap_sha256=first[1], last_overlap_sha256=last[1],
                 prev_overlap_equal="" if prev is None else prev == first,
                 duplicated_station_slots=0, duplicated_bin_slots=0, bad_timestamps=0,
                 max_count=int(count.max()), min_raw_N=np.nanmin(triplet[0][ok]),
                 max_raw_N=np.nanmax(triplet[0][ok]), min_raw_E=np.nanmin(triplet[1][ok]),
                 max_raw_E=np.nanmax(triplet[1][ok]), min_raw_Z=np.nanmin(triplet[2][ok]),
                 max_raw_Z=np.nanmax(triplet[2][ok]))
    if prev is not None and first != prev:
        print("Different overlap", ym, prev[0], first[0], flush=True)
    return dict(code=np.array(names), count=count, B=B, mlt=mlt), stats, last


def select(train_hours):
    return sorted((s for s, h in train_hours.items() if h > 0 and s not in AE_CODES | DST_CODES),
                  key=lambda s: (-train_hours[s], s))[:68]


def coords(votes, angles, grid, chosen):
    lat, offset, strength = [], [], []
    order = np.argsort(90 - grid[0])
    for s in chosen:
        counts = votes[s][order]
        cdf = np.cumsum(counts)
        n = int(cdf[-1])
        require(n > 0 and abs(angles[s]) > 1e-8, "missing training coordinates " + s)
        mid = np.searchsorted(cdf, [(n+1)//2, (n+2)//2])
        lat.append(float(np.mean(90 - grid[0, order[mid]])))
        offset.append((np.angle(angles[s], deg=True)+180) % 360 - 180)
        strength.append(abs(angles[s])/n)
    return dict(mlat=np.asarray(lat), mlt_offset_deg=np.asarray(offset),
                mlt_offset_strength=np.asarray(strength))
