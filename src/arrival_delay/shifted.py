"""Array reference for labels under fixed late dispatch."""
import numpy as np


def targets(dst, ix, d):
    ix = np.asarray(ix, int)
    past = dst[ix[:, None]-np.arange(24)]
    if not ((ix >= 23).all() and np.isfinite(past).all() and (past > -50).all()):
        raise ValueError('Missing or disturbed history')
    h = ix[:, None]+np.arange(1, d+4)
    future = dst[h.clip(max=len(dst)-1)]
    observed = (h[:, -1] < len(dst)) & np.isfinite(future).all(1)
    storm = future <= -50
    first = np.argmax(storm, axis=1)
    return np.where(observed, np.where(storm.any(1) & (first >= d), first-d, -1), -2)


def weights(lead):
    return np.array([0., 1., 6., 12., 12.])[lead+2]
