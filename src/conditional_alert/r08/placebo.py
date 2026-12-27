"""Fixed spatial permutations restricted to each hour's observed station slots."""
import numpy as np


SEEDS = (42, 137, 2026)
WIDTH = 68
# Generate the complete inventory orders once. Never reseed on a new mask.
_ORDERS = {
    seed: tuple(int(j) for j in np.random.Generator(
        np.random.PCG64(seed)).permutation(WIDTH))
    for seed in SEEDS
}


def order(seed):
    """Return a fresh copy of the complete donor order for a fixed seed."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed not in _ORDERS:
        raise ValueError("unregistered permutation")
    return np.asarray(_ORDERS[int(seed)], dtype=np.int64)


def permute(delta, valid, group, seed, *, return_indices=False):
    """Permute observed values within a row, preserving locations and counts.

    Each row is an hour and columns follow the same fixed inventory as group.
    Region IDs 0..3 include selected low-latitude stations. A negative ID
    excludes a station. Only valid finite values may be reassigned. Destinations
    follow increasing inventory index. Donors follow the full fixed order
    filtered to exactly those destinations. Other cells are unchanged.
    Optional indices identify each donor, with -1 for excluded cells.
    """
    d = np.asarray(delta, dtype=np.float64)
    v = np.asarray(valid)
    g = np.asarray(group)
    if d.ndim != 2 or d.shape[1] != WIDTH or v.shape != d.shape:
        raise ValueError("unaligned station data")
    if v.dtype.kind not in "biu" or not np.isin(v, (0, 1)).all():
        raise ValueError("expected validity bits")
    if g.shape != (WIDTH,) or g.dtype.kind not in "iu" or not np.isin(g, (-1, 0, 1, 2, 3)).all():
        raise ValueError("invalid region index")
    perm = order(seed)
    out = d.copy(order="C")
    if return_indices:
        indices = np.full(d.shape, -1, dtype=np.int16)
    for start in range(0, len(d), 512):
        sl = slice(start, start + 512)
        mask = v[sl].astype(bool) & np.isfinite(d[sl]) & (g >= 0)
        row, target = np.nonzero(mask)
        source_rows, offset = np.nonzero(mask[:, perm])
        if not np.array_equal(row, source_rows):
            raise ValueError("permutation crossed an hour boundary")
        donor = perm[offset]
        out[sl][row, target] = d[sl][row, donor]
        if return_indices:
            indices[sl][row, target] = donor
    return (out, indices) if return_indices else out
