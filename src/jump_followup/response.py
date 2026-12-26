"""Recent hourly changes, oldest to newest, grouped by absolute latitude."""

import numpy as np


def _nanmedian_last_axis(values):
    """Median over the last axis ignoring non-finite values.

    An empty or all-missing slice returns NaN so callers can distinguish it
    from a real zero response.
    """
    if values.shape[-1] == 0:
        return np.full(values.shape[:-1], np.nan, dtype=float)

    finite = np.isfinite(values)
    count = finite.sum(axis=-1)
    ordered = np.sort(np.where(finite, values, np.inf), axis=-1)
    last = ordered.shape[-1] - 1
    lo_idx = np.clip((count - 1) // 2, 0, last)
    hi_idx = np.clip(count // 2, 0, last)
    lo = np.take_along_axis(ordered, lo_idx[..., None], axis=-1)[..., 0]
    hi = np.take_along_axis(ordered, hi_idx[..., None], axis=-1)[..., 0]
    med = 0.5 * (lo + hi)
    return np.where(count > 0, med, np.nan)


def _regional_median(x, station_mask):
    """Median hourly change over a station group for each sample and hour."""
    if not np.any(station_mask):
        return np.full(x.shape[:2], np.nan, dtype=float)
    return _nanmedian_last_axis(x[:, :, station_mask])


def _recent_positive_peak(regional_median):
    """Strongest positive regional response in the last three hours."""
    recent = regional_median[:, -3:]
    finite = np.isfinite(recent)
    has_value = finite.any(axis=1)
    peak = np.max(np.where(finite, recent, -np.inf), axis=1)
    peak = np.where(has_value, peak, 0.0)
    return np.maximum(0.0, peak)


def features(x, lat):
    """Build four regional response features with shape [N, 4].

    Low and mid positive peaks, low peak minus latest change when positive,
    fraction of negative changes through mid latitudes. These descriptive
    quantities do not identify a physical cause.

    Empty latitude groups, all-missing slices, and non-finite inputs contribute
    zero, so the returned array is always finite. No statistic across the batch
    axis is used.
    """
    x = np.asarray(x, dtype=float)
    lat = np.asarray(lat, dtype=float).reshape(-1)

    if x.ndim != 3 or x.shape[1] != 4:
        raise ValueError("x must have shape [N, 4, 68]")
    if x.shape[2] != lat.shape[0]:
        raise ValueError("lat length must match the station axis of x")

    n = x.shape[0]
    if n == 0:
        return np.zeros((0, 4), dtype=float)

    abs_lat = np.abs(lat)
    finite_lat = np.isfinite(abs_lat)
    low_mask = finite_lat & (abs_lat <= 30.0)
    mid_mask = finite_lat & (abs_lat > 30.0) & (abs_lat <= 60.0)

    low_med = _regional_median(x, low_mask)
    mid_med = _regional_median(x, mid_mask)

    low_peak = _recent_positive_peak(low_med)
    mid_peak = _recent_positive_peak(mid_med)

    low_latest = low_med[:, -1]
    latest_valid = np.isfinite(low_latest)
    low_decline = np.where(
        latest_valid & (low_peak > 0.0),
        np.maximum(0.0, low_peak - np.where(latest_valid, low_latest, 0.0)),
        0.0,
    )

    broad_mask = low_mask | mid_mask
    if np.any(broad_mask):
        latest = x[:, -1, :][:, broad_mask]
        valid = np.isfinite(latest)
        negative = valid & (latest < 0.0)
        valid_count = valid.sum(axis=1)
        negative_fraction = np.divide(
            negative.sum(axis=1),
            valid_count,
            out=np.zeros(n, dtype=float),
            where=valid_count > 0,
        )
    else:
        negative_fraction = np.zeros(n, dtype=float)

    out = np.column_stack(
        [low_peak, mid_peak, low_decline, negative_fraction]
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
