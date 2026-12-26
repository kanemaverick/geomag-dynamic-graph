"""Separate coverage-dependent gain from temporal weighting."""
from pathlib import Path
import sys

import numpy as np

from excursion import train_blocks
from innovation import series, update

VIEWS = ('raw', 'state', 'mid', 'front', 'fixed')
REUSE = {(key, family): (key, family) for key in ('raw', 'state')
         for family in ('real', 'perm')}


def kernel(sign):
    c = (21 + sign * np.sqrt(105)) / 126
    return (5/6) * np.array([1/3 + c, 2/3 - 2*c, c])


def filtered(mask, channels):
    raw = channels['raw']
    measured = np.where(mask[:, 3:6] > 0, raw, np.nan)
    fixed, _ = update(measured, np.ones_like(raw))
    result = dict(raw=raw, state=channels['state'], fixed=fixed)
    for name, sign in [('mid', -1), ('front', 1)]:
        weights = kernel(sign)
        result[name] = np.column_stack([
            np.convolve(col, weights)[:len(col)] for col in raw.T])
    return result


if __name__ == '__main__':
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:6])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    source = series(qc, cache, stop, VIEWS, filtered)
    train_blocks(source, out, start, VIEWS, previous=Path(sys.argv[6]),
                 reuse=REUSE, shared=())
