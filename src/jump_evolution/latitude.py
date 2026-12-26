import numpy as np


def features(x, lat, age):
    """Zone-median normalized changes after jump hour j through t."""
    x = np.asarray(x, dtype=float)
    lat = np.abs(np.asarray(lat, dtype=float).reshape(-1))
    age = np.asarray(age, dtype=np.int64).reshape(-1)
    n, hours, _ = x.shape

    # Use only observed hours j+1..t (last `age` values in the window).
    t_idx = np.arange(hours)[None, :]
    needed = t_idx >= (hours - age)[:, None]  # [N, hours]
    ok = np.all(~needed[:, :, None] | np.isfinite(x), axis=1)  # [N, S]

    total = np.sum(np.where(needed[:, :, None], x, 0.0), axis=1)
    vals = np.where(ok, total / age[:, None], np.nan)

    zones = (
        lat <= 30.0,
        (lat > 30.0) & (lat <= 55.0),
        lat > 55.0,
    )
    out = np.zeros((n, 3), dtype=float)

    for z, zone in enumerate(zones):
        if not np.any(zone):
            continue
        v = vals[:, zone]
        finite = np.isfinite(v)
        cnt = finite.sum(axis=1)
        s = np.sort(np.where(finite, v, np.nan), axis=1)
        lo = np.maximum((cnt - 1) // 2, 0)
        hi = np.maximum(cnt // 2, 0)
        a = np.take_along_axis(s, lo[:, None], axis=1)[:, 0]
        b = np.take_along_axis(s, hi[:, None], axis=1)[:, 0]
        med = 0.5 * (a + b)
        out[:, z] = np.where(cnt > 0, med, 0.0)

    return out
