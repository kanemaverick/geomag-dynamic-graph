"""Nested timing comparisons and independent checks of paired logistic ranking."""
import numpy as np


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def columns(X, model):
    """The three paired models use exactly the same columns as the extended baseline."""
    _check(model in ("F", "X", "T", "N", "M") and X.dtype == np.float64 and
           X.ndim == 2 and X.shape[1] == 8 and np.isfinite(X).all(), "design layout")
    return np.ascontiguousarray(X[:, :5] if model == "F" else X)


def split_pairs(rows, model):
    """Keep annual order and per-anchor order. Do not divide mass across types."""
    _check(model in ("T", "N", "M"), "unknown pair mode")
    a,b,w,k = map(np.asarray, rows)
    _check(a.ndim == 1 and a.shape == b.shape == w.shape == k.shape and
           a.dtype == b.dtype == np.int64 and w.dtype == np.float64 and k.dtype == np.int8 and
           (a >= 0).all() and (b >= 0).all() and (a != b).all() and (np.diff(a) >= 0).all()
           and (w > 0.).all() and np.isfinite(w).all() and np.isin(k, [0, 1]).all(),
           "invalid ordering or pair fields")
    if model == "M":
        return a,b,w,k
    keep = k == int(model == "N")
    return a[keep],b[keep],w[keep],k[keep]


def pair_stats(rows):
    a,b,w,k = split_pairs(rows, "M")
    _,reuse = np.unique(b, return_counts=True)
    total = float(w.sum())
    return dict(pairs=len(w), no_pairs=bool(len(w)==0), anchors=int(len(np.unique(a))), distinct_negatives=len(reuse),
                max_reuse=int(reuse.max()) if len(reuse) else 0, same_rows=int((k==0).sum()),
                matched_rows=int((k==1).sum()), same_weight=float(w[k==0].sum()),
                matched_weight=float(w[k==1].sum()), weight=total,
                effective=total**2/float(w @ w) if len(w) else 0.)


def audit_year(t, lead, events, n, X, rows, offset=0):
    """Rebuild the admissible set independently using a calendar exclusion mask."""
    a,b,w,k = split_pairs(rows,"M")
    _check(t.ndim == 1 and t.shape == lead.shape and X.ndim == 2 and len(X)==len(t)
           and X.shape[1]>=2 and np.isfinite(X[:, :2]).all() and n >= 64
           and t.dtype.kind in "iu" and (np.diff(t)>0).all() and (t>=61).all()
           and (t<=n-6).all() and offset>=0, "selected hour keys")
    _check(events.ndim == 1 and events.dtype.kind in "iu" and
           (events>=24).all() and (events<n).all() and (np.diff(events)>=25).all(),"event axis")
    # Use the full event record even if the corresponding issue was removed by the training mask.
    possible = np.ones(n, dtype=bool)
    possible[:85] = False
    possible[n-26:] = False
    truth = np.full(n,99,dtype=np.int16)
    for event in events:
        e = int(event)
        possible[max(0,e-24):e+25] = False
        for d in (-1,0,1,2,3,4):
            if e-d < n:
                truth[e-d] = d
    _check(np.array_equal(lead,truth[t]), "first-passage labels")
    index = np.full(n,-1,dtype=np.int64)
    index[t] = np.arange(len(t))
    risk = np.maximum(X[:,0],X[:,1])
    pool = np.flatnonzero(possible[t])
    slot = 0
    anchors = np.flatnonzero((lead==1)|(lead==2))
    for i in anchors:
        e = int(t[i]+lead[i])
        j = index[e]
        # Stable ordering preserves the earlier UTC hour on exact ties.
        pick = pool[np.argsort(np.abs(risk[pool]-risk[i]), kind="stable")[:3]]
        same = [j] if j>=0 and lead[j]==0 else []
        for typ, group in enumerate((same,pick)):
            for donor in group:
                _check(slot<len(w) and (a[slot],b[slot],k[slot],w[slot]) ==
                       (i+offset,donor+offset,typ,1./len(group)), "paired row mismatch")
                slot += 1
    _check(slot==len(w),"extra pair")
    return dict(positive_hours=len(anchors), admissible_non_events=len(pool),
                absent_same=int(len(anchors)-(k==0).sum()),
                absent_matched=int(len(anchors)-len(np.unique(a[k==1]))))


def components(X, target, coef, rows):
    """Independent data, regularizer and pair losses, with no intercept in a pair."""
    _check(X.ndim == 2 and coef.shape==(X.shape[1]+1,) and target.shape==(len(X),),
           "coefficient or target layout")
    penalty = 5.*float(coef[1:] @ coef[1:])
    grad = np.r_[0.,10.*coef[1:]]
    base = 0.
    paired = [0.,0.]
    for start in range(0,len(X),4096):
        sl = slice(start,start+4096)
        D = np.column_stack((np.ones(len(X[sl])),X[sl]))
        z = D @ coef
        base += float(np.sum(np.logaddexp(0.,z)-target[sl]*z))
        grad += D.T @ (np.exp(-np.logaddexp(0.,-z))-target[sl])
    if rows is not None:
        a,b,w,k = split_pairs(rows,"M")
        _check((a<len(X)).all() and (b<len(X)).all(),"global row index")
        for start in range(0,len(a),4096):
            sl = slice(start,start+4096)
            D = np.column_stack((np.zeros(len(a[sl])),X[a[sl]]-X[b[sl]]))
            z = D @ coef
            loss = w[sl]*np.logaddexp(0.,-z)
            for code in (0,1):
                paired[code] += float(loss[k[sl]==code].sum())
            grad += D.T @ (w[sl]*(np.exp(-np.logaddexp(0.,-z))-1.))
    return dict(row_loss=base, penalty=penalty, same_loss=paired[0], matched_loss=paired[1],
                total=base+penalty+sum(paired), gradient_inf=float(np.abs(grad).max())), grad
