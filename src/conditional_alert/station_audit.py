"""FOLD-only independent time, reference, selection and coverage checks for station data."""
from __future__ import annotations

import calendar
import numpy as np


def expected_split(c, y):
    if not (2012 <= c <= 2019 and 2012 <= y <= 2021):
        raise ValueError("outside development")
    if y <= c:
        return "fit"
    if y == c + 1:
        return "forward" if c == 2012 else "val"
    if y == c + 2 and c >= 2013:
        return "eval"
    raise ValueError("wrong cutoff")


def check_meta(meta, c, year, codes, expected_codes):
    split = expected_split(c, year)
    fold = "B2013" if c == 2012 else f"F{c+2}"
    hours = 24 * (365 + calendar.isleap(year))
    for k, v in dict(track="FOLD", fit_through=c, year=year, fold=fold, split=split, view="dst1",
                     n=hours, N=hours-63).items():
        if meta.get(k) != v:
            raise ValueError(f"{year} wrong {k}: {meta.get(k)} vs {v}")
    if list(codes) != list(expected_codes) or len(set(codes)) != len(codes):
        raise ValueError("pool order changed")
    for k in ("input_hash", "sample_hash"):
        h = meta[k]
        if len(h) != 64 or set(h.lower())-set("0123456789abcdef"):
            raise ValueError("malformed hash")


def validate_coverage(block, mlat):
    """Second construction: integer counts directly at issue windows, with no row filtering."""
    v = block["station_valid"]
    active = block["selected"]
    t = block["t"].astype(int)
    h = t - 1 - int(block["lag"])
    if (v[0].any() or v[:, ~active].any() or not np.array_equal(h, block["station_h"]) or
            not np.array_equal(t, np.arange(61, len(v)-2))):
        raise ValueError("station clock or mask")
    for j in range(3):
        ids = active & (np.searchsorted([40., 60.], np.abs(mlat), side="right") == j)
        denom = int(ids.sum())
        if denom != block["band_n"][j] or (denom == 0) != block["empty_band"][j]:
            raise ValueError(f"wrong band denominator {j}")
        hours = v[:, ids].sum(1)
        expected = np.stack((hours[h], (2*hours[h]-hours[h-1]-hours[h-2])*.5), axis=1)
        diff = abs(expected/max(1, denom)-block["coverage"][:, 2*j:2*j+2])
        bad = (~np.isfinite(diff)) | (diff > 1e-14)
        if bad.any():
            raise ValueError(f"coverage mismatch, band={j}, t={t[np.where(bad)[0][0]]}")
    return True


def reconstruct_network(years, cutoff, valid, times, ref_present):
    """Recount only fit masks, before subsetting. Month counts use calendar UTC."""
    if list(years) != list(range(2012, cutoff+1)) or not len(years):
        raise ValueError("only complete fit years through cutoff")
    if not len(years) == len(valid) == len(times):
        raise ValueError("unaligned network years")
    total = np.zeros_like(ref_present, dtype=np.int64)
    denominator = 0
    for y, v, utc in zip(years, valid, times):
        n = 24 * (365+calendar.isleap(y))
        if (v.dtype != bool or v.shape != (n, len(ref_present)) or v[0].any() or
                not np.array_equal(utc, np.datetime64(str(y), "h")+np.arange(n))):
            raise ValueError("year boundary or missing hours")
        total += v.sum(0)
        denominator += n-1
    months = times[-1].astype("datetime64[M]").astype(int) % 12
    active_months = np.sum([valid[-1][months == m].any(0) for m in range(12)], axis=0)
    main = np.asarray(ref_present, bool) & (total >= 100)
    subset = main & (total*4 >= denominator*3) & (active_months >= 6)
    return dict(main=main, subset=subset, valid_count=total, possible=denominator,
                active_months=active_months, fraction=total/denominator)


def check_frozen_stations(parts, c, ref_present):
    """Audit the exposed dH grid. Does not recreate the production QC."""
    years = sorted(parts)
    fit = list(range(2012, c+1))
    if years[:len(fit)] != fit:
        raise ValueError("missing fit years")
    anchor = parts[2012]
    for year in years:
        expected_split(c, year)
        d = parts[year]
        for key in ("codes", "main", "subset", "mlat"):
            if not np.array_equal(d[key], anchor[key]):
                raise ValueError(f"{year} changed {key} after cutoff")
        if (d["valid"][0].any() or not np.array_equal(d["valid"], np.isfinite(d["delta"]))
                or d["valid"][:, ~anchor["main"]].any()):
            raise ValueError("illegal dH support")
    if (anchor["main"] & ~np.asarray(ref_present, bool)).any():
        raise ValueError("station admitted without reference")
    for code in (("CKI", "MOS") if c == 2012 else ("MOS",) if c == 2013 else ()):
        if ref_present[list(anchor["codes"]).index(code)]:
            raise ValueError(f"{code}: expected no_ref for C={c}")
    check = reconstruct_network(fit, c, [parts[y]["valid"] for y in fit],
                                [parts[y]["time"] for y in fit], ref_present)
    for key in ("main", "subset"):
        if not np.array_equal(anchor[key], check[key]):
            raise ValueError(f"bad {key} selection at C={c}")
    return check


def reference_oracle(fit_arrays):
    """Small synthetic unit-test oracle. Caller passes only presliced fit arrays."""
    field = np.concatenate(fit_arrays)
    mag = np.linalg.norm(field, axis=-1)
    ok = np.isfinite(field).all(-1) & (mag >= 18000.) & (mag <= 75000.)
    ref = np.full((field.shape[1], 4), np.nan)
    for j in range(field.shape[1]):
        if ok[:, j].any():
            ref[j, :3] = np.median(field[ok[:, j], j], axis=0)
            ref[j, 3] = np.median(mag[ok[:, j], j])
    return ref


def diff_oracle(xyz, ref, mlat):
    """Independent synthetic QC boundary oracle, one annual array at a time."""
    mag = np.linalg.norm(xyz, axis=-1)
    good = np.isfinite(xyz).all(-1) & (mag >= 18000.) & (mag <= 75000.)
    limit = np.where(np.abs(mlat) < 60., 2000., 3500.)
    good &= (np.abs(xyz-ref[:, :3]) <= limit[:, None]).all(-1)
    good &= abs(mag-ref[:, 3]) <= limit
    h = np.where(good, np.hypot(xyz[:, :, 0], xyz[:, :, 1]), np.nan)
    delta = np.empty_like(h)
    delta[0] = np.nan
    delta[1:] = np.diff(h, axis=0)
    return delta
