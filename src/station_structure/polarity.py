"""Restrict reversal interactions to one direction of southward change."""
from pathlib import Path
import sys

import numpy as np

from coupling import blocks
from excursion import train_blocks

VIEWS = ('main', 'signed', 'up', 'down', 'absolute')
REUSE = {
    ('main', 'real'): ('main', 'real'),
    ('main', 'perm'): ('main', 'real'),
    ('signed', 'real'): ('coupled', 'real'),
}


def separate(row):
    old = row['views']
    base = old['real_main']
    assert base.shape[1] == 50 and np.all(base[:, 47:] == 0)
    views = {}
    for family in ('real', 'perm'):
        signed = old[family+'_coupled'][:, 47:]
        # T is nonnegative. Split T*S before centering or clipping.
        assert np.isfinite(signed).all()
        assert np.all(signed * base[:, 28:29] >= 0)
        terms = (signed, np.maximum(signed, 0), np.maximum(-signed, 0), abs(signed))
        views[family+'_main'] = base
        for name, term in zip(VIEWS[1:], terms, strict=True):
            x = base.copy()
            x[:, 47:] = term
            views[family+'_'+name] = x
    np.testing.assert_array_equal(views['real_signed'], old['real_coupled'])
    return {**row, 'views': views}


if __name__ == '__main__':
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:6])
    assert len(sys.argv) == 7 and (start, stop) in ((2015, 2021), (2022, 2024))
    source = (separate(row) for row in blocks(qc, cache, stop))
    train_blocks(source, out, start, VIEWS, previous=Path(sys.argv[6]), reuse=REUSE)
