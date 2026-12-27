import numpy as np


def features(bz, v, age):
    """Return [N, 3] ramp features: current E, enhancement, post-j mean E."""
    bz = np.asarray(bz, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    age = np.asarray(age, dtype=np.int64)
    n = bz.shape[0]

    # E is valid only where both Bz and speed are observed.
    good = np.isfinite(bz) & np.isfinite(v)
    e = np.full(bz.shape, np.nan, dtype=np.float64)
    e[good] = np.maximum(0.0, -bz[good]) * v[good] / 1000.0

    # Current hour t is the newest column; j = t - age.
    cur = e[:, -1]
    j = e.shape[1] - 1 - age
    base = e[np.arange(n), j]

    # Pairwise change requires both endpoints valid.
    ok = np.isfinite(cur) & np.isfinite(base)
    enh = np.where(ok, cur - base, 0.0)

    # Mean E strictly after j through t; ignore missing, empty group -> 0.
    cols = np.arange(e.shape[1], dtype=np.int64)
    after = cols[None, :] > j[:, None]
    valid = after & np.isfinite(e)
    total = np.where(valid, e, 0.0).sum(axis=1)
    count = valid.sum(axis=1)
    post = np.divide(total, count, out=np.zeros(n), where=count > 0)

    # Missing current E -> 0 to keep all outputs finite.
    cur = np.where(np.isfinite(cur), cur, 0.0)
    out = np.column_stack((cur, enh, post))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
