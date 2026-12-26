import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def features(D):
    def clean(a, lo, hi):
        a = np.asarray(a, dtype=np.float64)
        return np.where((a < lo) | (a > hi), 0.0, a)

    d = clean(D["dst"], -600.0, 150.0)
    bz = clean(D["bz"], -150.0, 150.0)
    v = clean(D["speed"], 0.0, 4000.0)
    n = clean(D["density"], 0.0, 500.0)
    p = clean(D["pressure"], 0.0, 200.0)

    def avg(a, w):
        return a[:, :w].mean(axis=1)

    def lo(a, w):
        return a[:, :w].min(axis=1)

    def hi(a, w):
        return a[:, :w].max(axis=1)

    def neg(a, w):
        return (a[:, :w] < 0.0).mean(axis=1)

    south = np.maximum(0.0, -bz)
    cpl = (np.maximum(v, 0.0) / 400.0) ** (4.0 / 3.0) * south ** (2.0 / 3.0)
    efield = v * south / 1000.0
    d1 = d[:, 1] - d[:, 0]
    d3 = d[:, 3] - d[:, 0]
    d6 = d[:, 6] - d[:, 0]
    d12 = d[:, 12] - d[:, 0]
    bz6 = avg(bz, 6)
    bz12 = avg(bz, 12)
    bs3, bs6, bs12 = avg(south, 3), avg(south, 6), avg(south, 12)
    trig_s = avg(np.maximum(0.0, -bz - 5.0), 3)
    trig_v = avg(np.maximum(0.0, v - 500.0) * np.maximum(0.0, -bz - 2.0), 6) / 1000.0
    trig_d = np.maximum(0.0, d3 - 5.0) * np.maximum(0.0, bs3)
    trig_p = avg(np.maximum(0.0, p - 4.0) * np.maximum(0.0, -bz), 3)

    cols = [
        d[:, 0], avg(d, 3), avg(d, 6), avg(d, 12), lo(d, 6), lo(d, 12), hi(d, 24) - lo(d, 24),
        d1, d3, d6, d12,
        bz[:, 0], lo(bz, 3), lo(bz, 6), lo(bz, 12), bz6, bz12,
        neg(bz, 3), neg(bz, 6), neg(bz, 12), bz6 - bz[:, 0],
        bs3, bs6, bs12,
        v[:, 0], avg(v, 3), avg(v, 6), avg(v, 12), hi(v, 6), hi(v, 24), v[:, 0] - v[:, 3], v[:, 0] - v[:, 6],
        n[:, 0], avg(n, 3), avg(n, 6), hi(n, 6), n[:, 0] - n[:, 3],
        p[:, 0], avg(p, 3), avg(p, 6), hi(p, 6), p[:, 0] - p[:, 3],
        avg(efield, 3), avg(efield, 6), avg(efield, 12),
        avg(cpl, 3), avg(cpl, 6),
        trig_s, trig_v, trig_d, trig_p,
    ]
    return np.column_stack(cols).astype(np.float64)


def fit(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    y = (Y.max(axis=1) > 0.5).astype(np.int8)
    early = (Y[:, 1] > 0.5) | (Y[:, 2] > 0.5)
    w = np.ones(len(y), dtype=np.float64)
    w[y == 1] = 2.5
    w[early] = 6.0
    model = HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=100, max_leaf_nodes=15, max_depth=3,
        min_samples_leaf=40, l2_regularization=1.0, early_stopping=False,
        random_state=42,
    )
    model.fit(X, y, sample_weight=w)
    return model
