"""Solar-wind southward-coupling + Dst-history early-warning model."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def features(D):
    """Per-row physical features from [N, 24] arrays (column 0 is hour t)."""
    dst = np.asarray(D["dst"], dtype=np.float64)
    bz = np.asarray(D["bz"], dtype=np.float64)
    spd = np.asarray(D["speed"], dtype=np.float64)
    den = np.asarray(D["density"], dtype=np.float64)
    pre = np.asarray(D["pressure"], dtype=np.float64)

    dst = np.clip(np.nan_to_num(dst, nan=0.0, posinf=0.0, neginf=0.0), -500.0, 100.0)
    bz = np.clip(np.nan_to_num(bz, nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
    spd = np.clip(np.nan_to_num(spd, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 2000.0)
    den = np.clip(np.nan_to_num(den, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 100.0)
    pre = np.clip(np.nan_to_num(pre, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 200.0)

    bs = np.maximum(-bz, 0.0)                 # southward IMF
    vbs = spd * bs * 1.0e-3                   # coupling rate, mV/m
    cs_bs = np.cumsum(bs, axis=1)
    cs_vbs = np.cumsum(vbs, axis=1)

    dst_min6 = dst[:, :6].min(axis=1)
    dst_min24 = dst[:, :24].min(axis=1)
    dst_mean6 = dst[:, :6].mean(axis=1)
    dst_t1 = dst[:, 0] - dst[:, 1]
    dst_t3 = dst[:, 0] - dst[:, 3]
    dst_t6 = dst[:, 0] - dst[:, 6]

    dcorr = dst - 7.26 * np.sqrt(pre)         # pressure-corrected Dst
    dcorr_t3 = dcorr[:, 0] - dcorr[:, 3]

    f = [
        dst[:, 0], dst_min6, dst_min24, dst_mean6, dst_t1, dst_t3, dst_t6,
        dcorr[:, 0], dcorr_t3,
        bz[:, 0], bs[:, 0], cs_bs[:, 2] / 3.0, cs_bs[:, 5] / 6.0,
        bs[:, :6].max(axis=1),
        vbs[:, 0], cs_vbs[:, 2], cs_vbs[:, 5], cs_vbs[:, 11], cs_vbs[:, 23],
        spd[:, 0], spd[:, :6].mean(axis=1), spd[:, :6].max(axis=1),
        pre[:, 0], pre[:, :6].mean(axis=1), den[:, 0],
    ]
    return np.column_stack(f).astype(np.float64, copy=False)


def fit(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    y = (Y.max(axis=1) > 0.5).astype(np.int64)
    # Weight t+2 and t+3 more heavily (net lead >= 1 h after hour close).
    w = 1.0 + 5.0 * Y[:, 0] + 11.0 * (Y[:, 1] + Y[:, 2])
    w = w / w.mean()

    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.1, penalty="l2", solver="liblinear", max_iter=1000,
            tol=1e-4, random_state=42, fit_intercept=True,
        )),
    ])
    model.fit(X, y, clf__sample_weight=w)
    return model
