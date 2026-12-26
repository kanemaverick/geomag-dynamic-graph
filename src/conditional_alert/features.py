"""R01 FOLD. Pure, label-free transforms. Hour zero is Jan 1 00:00 UTC.
No archive readers or model fitting. The caller owns calendar and input hashes.
"""
from __future__ import annotations

import calendar
import numpy as np

WIND_DEFAULTS = dict(bz=0., speed=400., density=5., pressure=2.)
SHIFT_DAYS = (7, 14, 21)
NOISE_SEEDS = (17, 29, 42, 43, 73)
W_IDX = (*range(25), *range(35, 39))
M_IDX = tuple(range(43, 49))
S_IDX = (*range(25, 35), *range(39, 43))
HAZARD_IDX = (6, 9, 14, 16, 22, 43, 45, 47, 25, 27, 29, 41)
SCALE_IDX = (4, 14, 22)  # abs(raw visible Dst difference), coupling, pressure
VIEWS = {"W": W_IDX, "M": W_IDX + M_IDX, "S": tuple(range(49))}
NAMES = FEATURE_NAMES = (
    "dst_visible", "dst_min6", "dst_min24", "dst_mean6", "dst_delta1",
    "dst_delta3", "dst_delta6", "dst_corr", "dst_corr_delta3",
    "bz", "bs", "bs_mean3", "bs_mean6", "bs_max6", "vbs",
    "vbs_sum3", "vbs_sum6", "vbs_sum12", "vbs_sum24", "speed",
    "speed_mean6", "speed_max6", "pressure", "pressure_mean6", "density",
    "dh55_median3", "dh55_coherence3", "dh55_acceleration", "dh55_outlier",
    "polar_q75", "low_fall_q75", "joint_q75", "bipolar_q75",
    "dh55_positive_median", "dh55_mad",
    "drive_mean2", "drive_mean6", "pressure_pulse", "pressure_sustained",
    "low_positive_peak", "mid_positive_peak", "low_decline", "negative_fraction",
    "cover_low", "change_low", "cover_mid", "change_mid", "cover_high", "change_high"
)


def _vector(v, n=None):
    a = np.asarray(v, dtype=np.float64)
    if a.ndim != 1 or (n is not None and len(a) != n):
        raise ValueError("unaligned hourly or station vector")
    return a


def fit_wind(years, *, return_fallback=False):
    """Pass fit-only raw hourly mappings, in order (before clipping or fill)."""
    years = list(years)
    if not years:
        raise ValueError("no fit wind")
    fill, fallback = {}, {}
    for key, default in WIND_DEFAULTS.items():
        raw = np.concatenate([_vector(y[key], len(y["bz"])) for y in years])
        valid = raw[np.isfinite(raw)]
        fallback[key] = len(valid) == 0
        fill[key] = float(np.median(valid)) if len(valid) else default
    return (fill, fallback) if return_fallback else fill


def wind_features(dst, wind, t, wind_fill):
    """29 raw W features, Bz finite bits, and row-wise visible Dst information."""
    dst = _vector(dst)
    if not np.isfinite(dst).all():
        raise ValueError("incomplete Dst calendar, do not impute")
    wi = t[:, None] - 1 - np.arange(24)
    history = dst[wi - 1]
    d = history.clip(-500., 100.)
    bz_valid = np.isfinite(_vector(wind["bz"], len(dst)))
    out = {}
    for key in WIND_DEFAULTS:
        v = _vector(wind[key], len(dst))[wi]
        if not np.isfinite(wind_fill[key]):
            raise ValueError("nonfinite wind fill")
        out[key] = np.where(np.isfinite(v), v, wind_fill[key])
    bz = out["bz"].clip(-100., 100.)
    v = out["speed"].clip(0., 2000.)
    p = out["pressure"].clip(0., 200.)
    b = np.maximum(0., -bz)
    bs = b.cumsum(axis=1)
    vb = b * v * 1.e-3
    cs = vb.cumsum(axis=1)
    corr = d - 7.26 * np.sqrt(p)
    # The four extra drivers retain the published 6 h (oldest-first) limits.
    j = slice(5, None, -1)
    drive = b[:, j] * out["speed"][:, j].clip(0., 3000.) / 1000.
    dp = out["pressure"][:, j].clip(0., 500.)
    prior = dp[:, :4].mean(1)
    pulse = (dp[:, -2:].mean(1) - prior) / (prior + 5.)
    x = np.column_stack((
        d[:, 0], d[:, :6].min(1), d.min(1), d[:, :6].mean(1),
        d[:, 0]-d[:, 1], d[:, 0]-d[:, 3], d[:, 0]-d[:, 6],
        corr[:, 0], corr[:, 0]-corr[:, 3], bz[:, 0], b[:, 0],
        bs[:, 2]/3., bs[:, 5]/6., b[:, :6].max(1), vb[:, 0], cs[:, 2],
        cs[:, 5], cs[:, 11], cs[:, 23], v[:, 0], v[:, :6].mean(1),
        v[:, :6].max(1), p[:, 0], p[:, :6].mean(1),
        out["density"][:, 0].clip(0., 100.), drive[:, -2:].mean(1),
        drive.mean(1), pulse.clip(-5., 5.), dp.mean(1)
    ))
    return x, bz_valid, history


def _quantile(a, q=.5):
    """Linear quantile over the last axis. Empty is NaN, including width 0."""
    count = np.isfinite(a).sum(-1)
    if not a.shape[-1]:
        return np.full(count.shape, np.nan)
    s = np.sort(a, axis=-1)
    pos = np.maximum(count - 1, 0) * q
    def at(idx):
        return np.take_along_axis(s, idx.astype(int)[..., None], axis=-1)[..., 0]
    lo = at(np.floor(pos))
    return lo + (at(np.ceil(pos))-lo) * (pos % 1.)


def _ratio(num, count, minimum=1):
    return np.divide(num, count, out=np.full(count.shape, np.nan), where=count >= minimum)


def _means(a):
    return _ratio(np.nansum(a, axis=1), np.isfinite(a).sum(1))


def station_response(window, mlat):
    """14 values in S_IDX order, from three dH hours, oldest first."""
    r = np.asarray(window, dtype=np.float64)
    lat = _vector(mlat)
    if r.ndim != 3 or r.shape[1:] != (3, len(lat)):
        raise ValueError("expected [rows,3,stations]")
    r = np.where(np.isfinite(r), r, np.nan)
    a = abs(lat)
    group = r[:, :, a <= 55.]
    g = group.clip(-1.e4, 1.e4)
    avg = _means(g)
    n = np.isfinite(avg).sum(1)
    med = _quantile(avg)
    coherence = _ratio(np.nansum(np.tanh(-avg), axis=1), n, 2)
    acc = _quantile(g[:, -1] - _means(g[:, :2]))
    mad = _quantile(abs(avg-med[:, None]))
    lowest = np.min(np.where(np.isfinite(avg), avg, np.inf), axis=1, initial=np.inf)
    outlier = np.where(n >= 3, ((med-lowest)/(1.4826*mad+1.)).clip(0., 5.), np.nan)
    def q75(block):
        return _quantile(block.reshape((len(r), 3 * block.shape[-1])), .75)
    high = q75(abs(r[:, :, a >= 55.]))
    fall = q75(np.maximum(0., -r[:, :, a <= 40.]))
    north = q75(abs(r[:, :, lat >= 55.]))
    south = q75(abs(r[:, :, lat <= -55.]))
    current = group[:, -1]
    level = _quantile(current)
    spread = _quantile(abs(current-level[:, None]))
    def peak(region):
        values = _quantile(r[:, :, region])
        valid = np.isfinite(values)
        mx = np.max(np.where(valid, values, -np.inf), axis=1)
        return np.where(valid.any(1), np.maximum(0., mx), np.nan), values[:, -1]
    low, last = peak(a <= 30.)
    mid, _ = peak((a > 30.) & (a <= 60.))
    decline = np.where(np.isfinite(last), np.where(low > 0., np.maximum(0., low-last), 0.), np.nan)
    broad = r[:, -1, a <= 60.]
    neg = _ratio((broad < 0.).sum(1), np.isfinite(broad).sum(1))
    return np.column_stack((med, coherence, acc, outlier, high, fall, np.minimum(high, fall),
                            np.minimum(north, south), np.maximum(0., level), spread,
                            low, mid, decline, neg))



def coverage_features(valid, mlat, selected, h):
    """Fixed denominators. h is the latest usable observation index per row."""
    a = abs(_vector(mlat))
    bands = np.array([a < 40., (a >= 40.) & (a < 60.), (a >= 60.) & (a <= 90.)])
    bands &= selected
    size = bands.sum(1)
    count = np.column_stack([valid[:, mask].sum(1) for mask in bands])
    ratios = np.divide(count, size, where=(size != 0), out=np.zeros_like(count, dtype=float))
    now = ratios[h]
    change = now - (ratios[h-1]+ratios[h-2])*.5
    return np.stack((now, change), axis=2).reshape((-1, 6)), size, count


def station_features(year, t, delta, mlat, selected, *, lag=0, shift_days=0, seed=None):
    """Build M/S for a full UTC clock. Never discard an unavailable hour."""
    if lag not in (0, 1) or shift_days not in (0, *SHIFT_DAYS) or seed not in (None, *NOISE_SEEDS):
        raise ValueError("unregistered control")
    if seed is not None and shift_days:
        raise ValueError("controls are mutually exclusive")
    t, delta = np.asarray(t), np.asarray(delta, dtype=np.float64)
    selected, lat = np.asarray(selected), _vector(mlat)
    if (selected.dtype != bool or selected.shape != lat.shape or delta.ndim != 2 or
            delta.shape[1] != len(lat) or not np.isfinite(lat).all() or (abs(lat) > 90.).any()):
        raise ValueError("bad station axes or magnetic latitude")
    if (t.dtype.kind not in "iu" or not np.array_equal(t, np.arange(61, len(delta)-2)) or
            not 64 <= len(delta) <= (365 + calendar.isleap(year))*24):
        raise ValueError("expected one continuous annual issue clock")
    if np.isfinite(delta[0]).any():
        raise ValueError("cross-year dH")
    valid = np.isfinite(delta) & selected
    h = t.astype(np.int64) - 1 - lag
    coverage, band_n, band_count = coverage_features(valid, lat, selected, h)
    w = h[:, None] - np.array([2, 1, 0])
    def make_rows(rows):
        real = station_response(np.where(valid[rows], delta[rows], np.nan), lat)
        support = np.isfinite(real)
        if shift_days:
            donor = rows - 24 * shift_days
            # No negative indexing. Both masks must hold for each station-hour.
            ix = np.maximum(0, donor)
            available = valid[rows] & valid[ix] & (donor >= 0)[..., None]
            shifted = station_response(np.where(available, delta[ix], np.nan), lat)
            real = np.where(support, shifted, np.nan)
        return real, support
    responses = np.empty((len(h), 14))
    support = np.empty_like(responses, dtype=bool)
    for start in range(0, len(h), 1024):
        k = slice(start, start + 1024)
        responses[k], support[k] = make_rows(w[k])
    if seed is not None:
        # Fixed UTC-major then S_IDX order, generate even for ineligible/missing slots.
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, int(year)])))
        responses = np.where(support, rng.standard_normal((len(delta), 14))[t], np.nan)
    return dict(coverage=coverage, response=responses, response_valid=support,
                source_valid=np.isfinite(responses), station_valid=valid, station_h=h,
                band_n=band_n, empty_band=band_n == 0, band_count=band_count,
                selected=selected.copy(), lag=lag, shift_days=shift_days, seed=seed)


def assemble(W, coverage, response):
    """Map the compact weather block to the registered 49 slots."""
    x = np.empty((len(W), 49), dtype=float)
    for idx, block in ((W_IDX, W), (M_IDX, coverage), (S_IDX, response)):
        if np.shape(block) != (len(x), len(idx)):
            raise ValueError("inconsistent feature shapes")
        x[:, idx] = block
    if not np.isfinite(x[:, W_IDX + M_IDX]).all() or np.isinf(x).any():
        raise ValueError("only missing station statistics can be NaN")
    return x


def build_year(year, dst, wind, delta, mlat, selected, wind_fill, *, lag=0, shift_days=0, seed=None):
    """Single-year raw path for independent cross-checks and synthetic fixtures."""
    if len(dst) != len(delta):
        raise ValueError("unaligned hours")
    t = np.arange(61, len(dst)-2, dtype=np.int32)
    station = station_features(year, t, delta, mlat, selected, lag=lag, shift_days=shift_days, seed=seed)
    W, bz_valid, history = wind_features(dst, wind, t, wind_fill)
    bz3 = _vector(wind["bz"])[t[:, None]-[3, 2, 1]]
    missing3 = ~np.isfinite(bz3).all(1)
    return dict(year=year, t=t, issue_utc=np.datetime64(f"{year}-01-01T00", "h")+t,
                x_raw=assemble(W, station["coverage"], station["response"]),
                eligible=(history > -50.).all(1), complete=t+4 < len(dst),
                D=history[:, 0], abs_dst1=abs(history[:, 0]-history[:, 1]),
                bz_valid=bz_valid, bz_missing3=missing3,
                bz_not_south3=(~missing3) & (bz3 >= 0).any(1),
                dst_drop_lt10=(history[:, 6]-history[:, 0] < 10.), **station)


def _identity(block):
    return int(block["shift_days"]), block["seed"], np.asarray(block["selected"], bool).tolist()


def fit_transformer(blocks, *, fit_through=None):
    """Fitted at a single cutoff and a single network/control. No lag refit."""
    blocks = list(blocks)
    if not blocks:
        raise ValueError("missing fit years")
    cutoff = int(blocks[-1]["year"]) if fit_through is None else int(fit_through)
    if [int(b["year"]) for b in blocks] != list(range(2012, cutoff + 1)):
        raise ValueError("fit years must be 2012..C, in order")
    identity = _identity(blocks[0])
    if any(_identity(b) != identity or b["lag"] != 0 for b in blocks):
        raise ValueError("mixed controls, network or delayed training")
    rows = np.concatenate([b["x_raw"][b["eligible"] & b["complete"]] for b in blocks])
    if not len(rows):
        raise ValueError("insufficient_fit")
    if np.isinf(rows).any() or not np.isfinite(rows[:, W_IDX + M_IDX]).all():
        raise ValueError("invalid fit input")
    count = np.isfinite(rows).sum(0)
    fill = np.zeros(49)
    for col in S_IDX:
        if count[col]:
            fill[col] = np.median(rows[np.isfinite(rows[:, col]), col])
    row = np.where(np.isfinite(rows), rows, fill)
    center = row.mean(0)
    std = row.std(0, ddof=0)
    locked = (count == 0) | (std < 1.e-8)
    return dict(fit_through=cutoff, n_fit=len(row), support=count, fill=fill, center=center,
                std=std, locked=locked, shift_days=identity[0], seed=identity[1], selected=identity[2])


def mask_view(x_std, view):
    """Close slots after standardization. The argument is never mutated."""
    if np.ndim(x_std) != 2 or np.shape(x_std)[1] != 49 or not np.isfinite(x_std).all():
        raise ValueError("expected finite [N,49]")
    x = np.zeros_like(x_std)
    x[:, VIEWS[view]] = x_std[:, VIEWS[view]]
    return x


def transform(block, params, view="S"):
    if _identity(block) != _identity(params):
        raise ValueError("transform belongs to a different control/network")
    raw = block["x_raw"]
    if np.isinf(raw).any() or not np.isfinite(raw[:, W_IDX+M_IDX]).all():
        raise ValueError("invalid transform input")
    x = np.where(np.isfinite(raw), raw, params["fill"])
    z = (x - params["center"]) / np.where(params["locked"], 1., params["std"])
    z[:, params["locked"]] = 0.
    return mask_view(np.clip(z, -8., 8.), view)


LAYOUT = "legacy43_m6"


def from_partition(year, online, eligibility, stations, diagnostics, *, network="main",
            lag=0, shift_days=0, seed=None):
    """Make an unscaled M/S block from separate calendar mappings. No labels accepted."""
    if network not in ("main", "subset"):
        raise ValueError("unregistered network")
    t, utc = np.asarray(online["t"]), np.asarray(online["issue_utc"])
    n = len(stations["time"])
    time = np.datetime64(f"{year}-01-01T00", "h") + np.arange(n)
    if (not np.array_equal(time, stations["time"]) or
            not np.array_equal(t, np.arange(61, n-2)) or
            not np.array_equal(time[t], utc)):
        raise ValueError("unaligned UTC clock")
    for d in (eligibility, diagnostics):
        if not np.array_equal(t, d["t"]) or not np.array_equal(utc, d["issue_utc"]):
            raise ValueError("mismatched issue keys")
    def bits(x, size):
        if x.dtype != bool or x.shape != (size,):
            raise ValueError("invalid mask")
        return x
    eligible = bits(eligibility["eligible"], len(t))
    complete = bits(eligibility["complete"], len(t))
    finite = bits(diagnostics["bz_finite"], n)
    missing = bits(diagnostics["bz_missing3"], len(t))
    if (not np.array_equal(t+4 < n, complete) or
            not np.array_equal(~finite[t[:, None]-[3, 2, 1]].all(1), missing)):
        raise ValueError("incorrect follow-up or pre-fill Bz flags")
    delta = stations["delta"]
    main = bits(stations["main"], len(stations["mlat"]))
    subset = bits(stations["subset"], len(main))
    if ((subset & ~main).any() or np.isfinite(delta[:, ~main]).any() or np.isinf(delta).any()
            or stations["valid"].dtype != bool or not np.array_equal(np.isfinite(delta), stations["valid"])):
        raise ValueError("invalid frozen network or dH mask")
    sta = station_features(year, t, delta, stations["mlat"], stations[network],
                           lag=lag, shift_days=shift_days, seed=seed)
    x = assemble(online["W"], sta["coverage"], sta["response"])
    if (online["W_std"].shape != (len(t), 29) or online["L_std"].shape != (len(t), 3)
            or not np.isfinite(online["L_std"]).all() or (abs(online["L_std"]) > 8).any()):
        raise ValueError("bad scaling axes")
    return dict(year=year, t=t, issue_utc=utc, x_raw=x, eligible=eligible, complete=complete,
                W_std=online["W_std"], L_std=online["L_std"], bz_valid=finite,
                bz_missing3=missing, network=network, **sta)


def transform_partition(block, params, view="S"):
    """Audit W_std against raw W, then put the original scaled W in unchanged."""
    x = transform(block, params, view)
    diff = abs(x[:, W_IDX] - block["W_std"])
    mismatch = (~np.isfinite(diff)) | (diff > 1.e-10)
    if mismatch.any():
        i, j = np.argwhere(mismatch)[0]
        raise ValueError(f"W_std mismatch at {block['issue_utc'][i]} column {W_IDX[j]}, diff={diff[i,j]}")
    x[:, W_IDX] = block["W_std"]
    return x
