import numpy as np
import pytest

from stages import compose, components


def test_crossing_roles():
    parts = dict(mask=(np.array([.5]), np.array([.3])),
                 state=(np.array([.2]), np.array([.7])))
    np.testing.assert_allclose(compose(parts, 'state')['cover'], [.35])
    np.testing.assert_allclose(compose(parts, 'state')['signal'], [.14])
    np.testing.assert_allclose(compose(parts, 'mask')['signal'], [.06])
    np.testing.assert_allclose(compose(parts, 'mask')['cover'], [.15])


def test_support_and_reference_identity():
    x = dict(h0=np.array([1., 0., 0.]), h1=np.array([0., 1., 0.]),
             h23=np.array([.5, .6, .7]), pool=np.array([0., 0., .7]))
    s, h = components(x, 3)
    np.testing.assert_array_equal(s, [0., 0., 1.])
    np.testing.assert_array_equal(s*h, x['pool'])
    with pytest.raises(AssertionError):
        components(x, 2)
    with pytest.raises(AssertionError):
        components(dict(x, pool=np.zeros(3)), 3)


@pytest.mark.parametrize('bad', [-.01, 1.01, np.nan, np.inf])
def test_invalid_component(bad):
    z = np.zeros(2)
    with pytest.raises(AssertionError):
        components(dict(h0=z, h1=np.array([bad, 0.]), h23=z, pool=z), 2)


def test_stages_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'stages'
    p = pd.read_csv(root/'paired.csv')
    old = pd.read_csv(root.parent/'hazards'/'annual.csv')
    annual = pd.read_csv(root/'annual.csv')
    for key, prev in [('cover_mask', 'pool_mask'), ('signal_state', 'pool_state')]:
        a = annual[annual.model == key].reset_index(drop=True)
        b = old[old.model == prev].assign(model=key).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('cover', 'signal'), ('base', 'mask', 'raw', 'perm'), target='state')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.cover_state-w['cover_'+row.reference])-(w.signal_state-w['signal_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
