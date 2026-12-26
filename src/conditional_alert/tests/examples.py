"""Small deterministic fixtures only. No observation or candidate files."""
import numpy as np

from conditional_alert.inputs import Training, Visible


def synthetic(n=1320, seed=514):
    rng = np.random.default_rng(seed)
    dst = rng.normal(-22., 3., n)
    events = np.arange(100, n - 6, 62)
    dst[events] = -50.
    t = np.arange(61, n - 2)
    eligible = (dst[t[:, None] - np.arange(2, 26)] > -50).all(1)
    complete = t + 4 < n
    D = dst[t-2]
    z = dst[t-1]
    lead = np.full(len(t), 99, dtype=int)
    for k in range(-1, 5):
        lead[np.isin(t + k, events)] = k
    x = rng.normal(size=(len(t), 49)).clip(-8., 8.)
    x[:, 0] = ((D + 22.) / 3.).clip(-8., 8.)
    L = np.column_stack((abs(dst[t-2] - dst[t-3]) / 5., x[:, 14], x[:, 22]))
    v = Visible(x, D, np.clip(L, -8., 8.))
    ok = eligible & complete
    train = Training(v.take(ok), np.full(ok.sum(), 2012), t[ok], z[ok], lead[ok])
    return train, v, t, eligible, complete, z, lead, events
