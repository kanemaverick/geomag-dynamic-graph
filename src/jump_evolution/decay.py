"""Median post-jump decline on common stations. Positive means falling."""
import numpy as np


def features(x, lat, age):
    x = np.asarray(x, dtype=float)[:, :, np.abs(lat) <= 55]
    out = np.zeros((len(x), 3))
    for k, (window, n) in enumerate(zip(x, age)):
        seq = window[-n-1:]
        valid = seq[:, np.isfinite(seq).all(0)]
        if valid.shape[1]:
            drop = -np.median(valid[1:].sum(0))
            out[k] = (drop/n, drop/max(5., np.median(valid[0])),
                      np.median(valid[-2]-valid[-1]))
    return out
