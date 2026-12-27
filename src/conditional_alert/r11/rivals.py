"""Independent within-year pair construction and donor diagnostics, NumPy only."""
import numpy as np


def reference_pairs(t, lead, events, n, X, mode="M", offset=0):
    """Match fit rows by year, with a full calendar including non-fit events.

    Each nonempty family contributes unit mass per positive. The returned
    indices address the concatenated training rows, not continuous hours.
    Kinds 0, 1, 2, 3 are onset, similar quiet, too early, and top quiet.
    """
    t, lead, events = map(np.asarray, (t, lead, events))
    X = np.asarray(X, dtype=np.float64)
    if mode not in ("T", "M", "H", "E", "D"):
        raise ValueError("unknown pairing rule")
    if not (isinstance(n, (int, np.integer)) and n >= 64 and
            isinstance(offset, (int, np.integer)) and offset >= 0):
        raise ValueError("calendar or base index")
    if (t.ndim != 1 or lead.shape != t.shape or events.ndim != 1 or
            any(v.size and v.dtype.kind not in "iu" for v in (t, lead, events)) or
            X.ndim != 2 or X.shape[0] != t.size or X.shape[1] < 2 or
            not np.isfinite(X[:, :2]).all()):
        raise ValueError("training alignment")
    t, lead, events = (v.astype(np.int64, copy=False) for v in (t, lead, events))
    if ((np.diff(t) <= 0).any() or (t < 61).any() or (t > n - 6).any() or
            (np.diff(events) < 25).any() or (events < 24).any() or (events >= n).any()):
        raise ValueError("clock range or order")
    valid = np.zeros(n, dtype=bool)
    valid[85:n-26] = True
    expected = np.full(n, 99, dtype=np.int16)
    for e in events:
        valid[e-24:e+25] = False
        hours = np.arange(e-4, min(e+2, n))
        expected[hours] = e - hours
    if not np.array_equal(expected[t], lead):
        raise ValueError("misaligned event labels")
    index = np.full(n, -1, dtype=np.int64)
    index[t] = np.arange(t.size)
    score = X[:, :2].max(axis=1)
    pool = np.flatnonzero(valid[t])

    def best(metric):
        # Linear scans keep the earliest hour at each tie.
        order = []
        for _ in range(min(3, len(metric))):
            at = int(np.argmin(metric))
            order.append(pool[at])
            metric[at] = np.inf
        return order

    high = best(-score[pool]) if mode == "H" else ()
    pos, neg, mass, kinds = [], [], [], []
    for i in np.flatnonzero((lead == 1) | (lead == 2)):
        e = t[i] + lead[i]
        groups = [(0, [index[e]] if index[e] >= 0 else [])]
        if mode in ("M", "D"):
            groups.append((1, best(abs(score[pool] - score[i]))))
        if mode == "H":
            groups.append((3, high))
        if mode in ("E", "D"):
            groups.append((2, [index[e-k] for k in (4, 3)
                               if index[e-k] >= 0 and lead[index[e-k]] == k]))
        for kind, choices in groups:
            for j in choices:
                pos.append(i + offset)
                neg.append(j + offset)
                mass.append(1.0 / len(choices))
                kinds.append(kind)
    return tuple(np.asarray(z, dtype=d) for z, d in
                 zip((pos, neg, mass, kinds), ("i8", "i8", "f8", "i1")))


def pair_summary(pos, neg, weight):
    """Return raw counts, concentration and weight-based effective counts."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    w = np.asarray(weight, dtype=np.float64)
    if (pos.ndim != 1 or pos.shape != neg.shape or pos.shape != w.shape or
            (w.size and (pos.dtype.kind not in "iu" or neg.dtype.kind not in "iu")) or
            (pos < 0).any() or (neg < 0).any() or (pos == neg).any() or
            not np.isfinite(w).all() or (w <= 0).any()):
        raise ValueError("pair support")
    keys, where, uses = np.unique(neg, return_inverse=True, return_counts=True)
    by_donor = np.bincount(where, weights=w)
    total = float(w.sum())
    return dict(pairs=len(w), positives=len(np.unique(pos)), negative_count=len(keys),
                max_reuse=int(uses.max(initial=0)), total_weight=total,
                effective_pairs=total ** 2 / float(w @ w) if len(w) else 0.,
                effective_donors=total ** 2 / float(by_donor @ by_donor) if len(w) else 0.)
