import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


def features(D):
    def arr(k):
        return np.asarray(D[k], dtype=np.float64)

    cols = []

    def put(v):
        cols.append(np.asarray(v, dtype=np.float64).reshape(-1, 1))

    def stats(k, lags=(1, 3), wins=(3, 6)):
        x = arr(k)
        put(x[:, 0])
        for lag in lags:
            put(x[:, 0] - x[:, lag])
        for win in wins:
            put(x[:, :win].mean(axis=1))
        return x

    dst = stats("dst", (1, 3, 6), (3, 6))
    put(dst.min(axis=1))
    put(dst.max(axis=1) - dst.min(axis=1))

    bz = stats("bz", (1, 3), (3, 6))
    put(bz[:, :3].min(axis=1))
    put(bz[:, :6].min(axis=1))
    put(np.maximum(-bz[:, :3], 0.0).mean(axis=1))

    speed = stats("speed", (1, 3, 6), (3, 6))
    put(speed[:, 0] * np.maximum(-bz[:, 0], 0.0))
    put((speed[:, :3] * np.maximum(-bz[:, :3], 0.0)).mean(axis=1))
    put((speed[:, :6] * np.maximum(-bz[:, :6], 0.0)).mean(axis=1))

    for k in ("density", "pressure"):
        stats(k)

    node = {k: stats(k) for k in ("low", "mid", "high", "north", "south", "common")}
    q10, q90 = stats("q10"), stats("q90")
    fracneg, active = stats("fracneg"), stats("active")

    def cross(a, b):
        put(a[:, 0] - b[:, 0])
        put((a[:, 0] - a[:, 1]) - (b[:, 0] - b[:, 1]))
        put((a[:, 0] - a[:, 3]) - (b[:, 0] - b[:, 3]))
        put(a[:, 0] - b[:, 1])
        put(a[:, 1] - b[:, 0])

    cross(node["high"], node["low"])
    cross(node["mid"], node["low"])
    cross(node["high"], node["mid"])
    cross(node["north"], node["south"])
    cross(q90, q10)
    put(node["high"][:, 0] - node["low"][:, 3])
    put(node["north"][:, 0] - node["south"][:, 3])
    put(fracneg[:, 0] - fracneg[:, 6])
    put(active[:, :6].min(axis=1))
    return np.column_stack(cols)


def fit(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.int8)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    y = (Y.max(axis=1) > 0).astype(np.int8)
    w = np.ones(len(y), dtype=np.float64)
    w[Y[:, 0] > 0] = 4.0
    w[(Y[:, 1] > 0) | (Y[:, 2] > 0)] = 8.0

    clf = ExtraTreesClassifier(
        n_estimators=80,
        max_depth=8,
        min_samples_leaf=80,
        max_features="sqrt",
        n_jobs=1,
        random_state=42,
        class_weight=None,
        bootstrap=False,
    )
    clf.fit(X, y, sample_weight=w)
    return clf
