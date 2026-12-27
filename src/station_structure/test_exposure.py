"""Exposure support, timing and matched interaction features."""
import numpy as np
from coupling import compose, driver
from exposure import augment, exposure


def test_order_and_support():
    x = np.array([-10., -5., 5., 0., -5., 10., -20.])
    a, b = np.tanh([1., 2.])
    k = np.array([5])
    np.testing.assert_allclose(exposure(x, k)[0], [1., (a+b)/4, a/2, (2*a+b)/6])
    np.testing.assert_array_equal(exposure(x, k), exposure(x[:-1], k))
    for i in range(6):
        bad = x.copy()
        bad[i] = np.nan
        assert not exposure(bad, k).any()
    np.testing.assert_array_equal(exposure(abs(x), k)[0], [1., 0., 0., 0.])


def test_disjoint_sections():
    u = np.eye(6)*-5.
    k = np.array([5])
    cols = np.vstack([exposure(row, k) for row in u])
    np.testing.assert_allclose(cols[:, 1], np.tanh(1.)*np.array([1, 1, 1, 1, 0, 0])/4)
    np.testing.assert_allclose(cols[:, 2], np.tanh(1.)*np.array([0, 0, 0, 0, 1, 1])/2)
    np.testing.assert_allclose(cols[:, 3], np.tanh(1.)/6)


def test_shared_and_missing():
    raw = np.array([np.nan, 0., -2., -4., 1., -3., -4., np.nan])
    k = np.array([5, 6, 7])
    wind = driver(raw, k)
    obs = np.zeros((3, 3, 6))
    obs[:, :, 5] = [.5, 0., .2]
    old = {}
    for tag, a in [('real', obs), ('perm', obs[:, ::-1])]:
        v = compose(np.zeros((3, 25)), wind, a)
        old.update({tag+'_'+key: value for key, value in v.items()})
    new = augment(dict(issue=k+1, views=old), raw)['views']
    assert len(new) == 10
    base = new['real_main']
    np.testing.assert_array_equal(base[:, 47], [0, 1, 0])
    np.testing.assert_allclose(base[0, 49:51], [np.tanh(.6)/2, np.tanh(.6)])
    np.testing.assert_allclose(base[2, 49:54], [0., 0., .5, 0., .2])
    assert not base[1, 49:].any()
    for x in new.values():
        assert x.shape == (3, 57)
        np.testing.assert_array_equal(x[:, :54], base[:, :54])
        assert not x[[0, 2], 54:].any()
    for tag in ('real_', 'perm_'):
        a, b, c = (new[tag+v][:, 54:] for v in ('prior', 'recent', 'mean'))
        np.testing.assert_allclose(2*a+b, 3*c, atol=1e-7)
        np.testing.assert_allclose(new[tag+'signed'][1, 54:], old[tag+'coupled'][1, 47:])
    np.testing.assert_array_equal(new['real_prior'][:, 54:], new['perm_prior'][:, 54:][:, ::-1])


def test_exposure_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'exposure'
    p = pd.read_csv(root/'paired.csv')
    pd.testing.assert_frame_equal(p[p.model == 'real_main'].reset_index(drop=True),
                                  p[p.model == 'perm_main'].assign(model='real_main').reset_index(drop=True))
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('real', 'perm'), ('main', 'signed', 'recent', 'mean'), target='prior')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.real_prior-w['real_'+row.reference])-(w.perm_prior-w['perm_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
