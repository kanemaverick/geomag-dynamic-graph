"""Station response functions. Windows are ordered from oldest to newest."""
import numpy as np

W_IDX = (*range(25), *range(35, 39))
M_IDX = tuple(range(43, 49))
S_IDX = (*range(25, 35), *range(39, 43))


def _vector(v, n=None):
    a = np.asarray(v, dtype=np.float64)
    if a.ndim != 1 or (n is not None and len(a) != n):
        raise ValueError("unaligned hourly or station vector")
    return a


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
