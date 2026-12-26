import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def features(D):
    def A(k): return np.asarray(D[k], dtype=np.float64)
    dst, bz, speed, den, pres = A("dst"), A("bz"), A("speed"), A("density"), A("pressure")
    low, mid, high = A("low"), A("mid"), A("high")
    common, q10, q90 = A("common"), A("q10"), A("q90")
    fneg, active, north, south = A("fracneg"), A("active"), A("north"), A("south")

    def d(x, k): return x[:, 0] - x[:, k]
    def avg(x, k): return x[:, :k + 1].mean(axis=1)
    def mn(x, k): return x[:, :k + 1].min(axis=1)
    def mx(x, k): return x[:, :k + 1].max(axis=1)
    def below(x, t, k): return (x[:, :k + 1] < t).mean(axis=1)

    sb0 = np.maximum(-bz[:, 0], 0.0)
    sb3 = np.maximum(-mn(bz, 3), 0.0)
    spread = q90[:, 0] - q10[:, 0]
    ns = north[:, 0] - south[:, 0]
    neg_groups = ((low[:, 0] < 0).astype(float) + (mid[:, 0] < 0).astype(float)
                  + (high[:, 0] < 0).astype(float)) / 3.0
    dst3 = d(dst, 3)
    sp0, pr0 = speed[:, 0], pres[:, 0]
    low0, mid0, high0 = low[:, 0], mid[:, 0], high[:, 0]
    com0, q10_0 = common[:, 0], q10[:, 0]
    fn0, act0 = fneg[:, 0], active[:, 0]

    F = [
        dst[:, 0], d(dst, 1), dst3, d(dst, 6), mn(dst, 6),
        bz[:, 0], mn(bz, 3), avg(bz, 3), below(bz, -5.0, 6),
        sp0, d(speed, 3), mx(speed, 6),
        den[:, 0], pr0, d(pres, 3),
        sb0, sb3,
        low0, d(low, 1), d(low, 3),
        mid0, d(mid, 1), d(mid, 3),
        high0, d(high, 1), d(high, 3), d(high, 6),
        com0, d(common, 1), d(common, 3), d(common, 6), mn(common, 3),
        q10_0, d(q10, 3), spread,
        fn0, d(fneg, 3), act0,
        north[:, 0], south[:, 0], ns, neg_groups,
        sp0 * sb0, pr0 * sb0, d(speed, 3) * sb0,
        dst[:, 0] * sb0, dst3 * fn0,
        low0 * high0, mid0 * high0,
        com0 * fn0, q10_0 * fn0,
        high0 * sb0, low0 * sb0, com0 * sb0,
        north[:, 0] * south[:, 0],
    ]
    return np.nan_to_num(np.column_stack(F), nan=0.0, posinf=0.0, neginf=0.0)


def fit(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    y = (Y.sum(axis=1) > 0).astype(int)
    early = (Y[:, 1:].sum(axis=1) > 0) if Y.shape[1] > 1 else (y == 1)
    w = np.ones(X.shape[0], dtype=np.float64)
    w[y == 1] = 25.0
    w[early] = 50.0
    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=0.1, penalty="l2", solver="lbfgs",
                                   max_iter=2000, random_state=42)),
    ])
    model.fit(X, y, clf__sample_weight=w)
    return model
