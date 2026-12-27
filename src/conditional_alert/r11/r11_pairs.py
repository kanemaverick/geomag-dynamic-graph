"""Ordered within-year ranking pairs. Takes only selected training rows and their calendar."""
import numpy as np


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def year_pairs(t, lead, events, n, X, mode="M", offset=0):
    """Return absolute positive/negative fit-row indices, weights, and type codes.

    Call once per training year in chronological order. t, lead, X have already
    been restricted to the same eligible, complete fit mask. events is the
    full annual crossing calendar. n counts hours in that calendar. offset is
    the cumulative number of fit rows in earlier years of the same fold.
    Types 0,1,2,3 mean zero lead, matched quiet, too early, and top quiet.
    """
    t, lead, events = (np.asarray(z) for z in (t, lead, events))
    X = np.asarray(X, dtype=np.float64)
    _check(mode in ("T", "N", "M", "H", "E", "D"), "pair mode")
    _check(isinstance(n, (int, np.integer)) and n >= 64 and
           isinstance(offset, (int, np.integer)) and offset >= 0, "annual clock")
    _check(t.ndim == lead.ndim == events.ndim == 1 and t.shape == lead.shape
           and X.ndim == 2 and len(X) == len(t) and X.shape[1] >= 2, "alignment")
    _check(all(a.size == 0 or a.dtype.kind in "iu" for a in (t, events, lead)), "integer keys")
    t, events, lead = (v.astype(np.int64, copy=False) for v in (t, events, lead))
    _check((np.diff(t) > 0).all() and (t >= 61).all() and (t <= n - 6).all(), "fit time")
    _check((np.diff(events) >= 25).all() and (events >= 24).all()
           and (events < n).all(), "event calendar")
    _check(np.isfinite(X[:, :2]).all(), "scores")
    loc = np.searchsorted(events, t - 1)
    first = np.r_[events, n + 99][loc] - t
    _check(np.array_equal(lead, np.where(first <= 4, first, 99)), "training lead")
    clock = {int(hour): i for i, hour in enumerate(t)}
    severity = np.maximum(X[:, 0], X[:, 1])
    quiet = ((t - 24 >= 61) & (t + 24 <= n - 3) &
             (np.searchsorted(events, t - 24, side="left") ==
              np.searchsorted(events, t + 24, side="right")))
    pool = np.flatnonzero(quiet)
    top = pool[np.lexsort((t[pool], -severity[pool]))[:3]] if mode == "H" else None
    pos, neg, weight, kind = [], [], [], []

    def add(i, js, code):
        for j in js:
            pos.append(offset + i)
            neg.append(offset + j)
            weight.append(1. / len(js))
            kind.append(code)

    for i in np.flatnonzero((lead == 1) | (lead == 2)):
        e = int(t[i] + lead[i])
        if mode != "N" and e in clock and lead[clock[e]] == 0:
            add(i, [clock[e]], 0)
        if mode in ("N", "M", "D"):
            gap = np.abs(severity[pool] - severity[i])
            add(i, pool[np.lexsort((t[pool], gap))[:3]], 1)
        elif mode == "H":
            add(i, top, 3)
        if mode in ("D", "E"):
            add(i, [clock[e-k] for k in (4, 3)
                    if e-k in clock and lead[clock[e-k]] == k], 2)
    return (np.asarray(pos, dtype=np.int64), np.asarray(neg, dtype=np.int64),
            np.asarray(weight, dtype=np.float64), np.asarray(kind, dtype=np.int8))
