"""Matched low-latitude station windows. NumPy only, one UTC year per call."""
import numpy as np


LAGS = (0, 1, 24)
STREAMS = {"P": ("A", "Q"), "G": ("A", "Q"), "L": ("A", "Q"), "T": ("A", "Q"),
           "PM": ("AM", "QM"), "GM": ("AM", "QM")}
PAIRS = (("P", "G"), ("P", "L"), ("P", "T"), ("P", "PM"), ("PM", "GM"), ("G", "GM"))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def common_support(t, delta, valid, main, mlat):
    """Return observation hours, a single station intersection, and its readiness."""
    t, d, v, active, lat = map(np.asarray, (t, delta, valid, main, mlat))
    _require(t.ndim == 1 and t.size and t.dtype.kind in "iu", "integer clock")
    h = t.astype(np.int64) - 1
    _require(d.ndim == 2 and v.shape == d.shape and v.dtype == bool
             and d.dtype.kind == "f" and active.shape == lat.shape == (d.shape[1],)
             and active.dtype == bool and np.isfinite(lat).all() and (abs(lat) <= 90).all(),
             "station axes")
    _require(h[0] >= 25 and h[-1] < len(d) and (np.diff(h) == 1).all(),
             "full clock with same-year differences")
    selected = active & (abs(lat) < 40.)
    use = np.broadcast_to(selected, (len(t), len(active))).copy()
    for lag in LAGS:
        use &= v[h-lag] & np.isfinite(d[h-lag])
    return h, use, use.sum(1) >= 2


def signals(t, delta, valid, main, mlat):
    """Signed, bounded median drops at current, 1 h earlier, and 24 h earlier."""
    h, use, ready = common_support(t, delta, valid, main, mlat)
    d = np.asarray(delta, dtype=np.float64)
    s = np.zeros((len(h), len(LAGS)), dtype=np.float64)
    indices = np.flatnonzero(ready)
    for start in range(0, len(indices), 512):
        row = indices[start:start+512]
        support = use[row]
        n = support.sum(1)
        j = np.arange(len(row))
        for col, lag in enumerate(LAGS):
            ordered = np.sort(np.where(support, d[h[row]-lag], np.inf), axis=1)
            lo, hi = ordered[j, (n-1)//2], ordered[j, n//2]
            # Arithmetic median of the selected stations; no padding in the reduction.
            md = .5 * (lo + hi)
            s[row, col] = np.tanh(-md / 10.)
    _require(np.isfinite(s).all(), "nonfinite station response")
    return dict(h=h, common=use, count=use.sum(1), I=ready, s=s)


def context(F, W, I):
    """Append readiness and the three fixed drivers to the annual five-column base."""
    f, w = (np.asarray(a, dtype=np.float64) for a in (F, W))
    ready = np.asarray(I)
    _require(ready.ndim == 1 and ready.size and ready.dtype == bool
             and f.shape == (len(ready), 5) and w.shape == (len(ready), 29)
             and np.isfinite(f).all() and np.isfinite(w).all(), "annual base or raw wind")
    g = np.tanh(w[:, 15] / 15.)
    r = np.tanh((w[:, 14] - (w[:, 15] - w[:, 14]) / 2.) / 5.)
    p = np.tanh(w[:, 27])
    return np.column_stack((f, ready, g, r, p))


def append_signal(G, s):
    """Only the final three columns differ across matched station times."""
    x = np.asarray(G, dtype=np.float64)
    v = np.asarray(s, dtype=np.float64)
    _require(v.ndim == 1 and v.size and x.shape == (len(v), 9) and np.isfinite(x).all()
             and np.isin(x[:, 5], (0., 1.)).all() and (np.abs(v) <= 1.).all()
             and (v[x[:, 5] == 0.] == 0.).all(), "station signal or support")
    tail = np.column_stack((v, v*x[:, 6], v*x[:, 8]))
    tail[x[:, 5] == 0.] = 0.
    return np.column_stack((x, tail))


def designs(F, W, t, delta, valid, main, mlat):
    """Return G, the three matched designs keyed by hours ago, and mask evidence."""
    evidence = signals(t, delta, valid, main, mlat)
    G = context(F, W, evidence["I"])
    views = {lag: append_signal(G, evidence["s"][:, i]) for i, lag in enumerate(LAGS)}
    return G, views, evidence

def all_views(F, FM, W, t, delta, valid, main, mlat):
    """Use one station intersection for both families. FM replaces both base streams."""
    G, matched, evidence = designs(F, W, t, delta, valid, main, mlat)
    GM = context(FM, W, evidence["I"])
    PM = append_signal(GM, evidence["s"][:, 0])
    x = dict(P=matched[0], G=G, L=matched[1], T=matched[24], PM=PM, GM=GM)
    _require(np.array_equal(G[:, 5:], GM[:, 5:]) and np.array_equal(PM[:, 5:], x["P"][:, 5:]),
             "source substitution changed station inputs")
    return x, evidence
