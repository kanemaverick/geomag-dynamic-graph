"""Clock, sign, missingness and matched single-source controls."""
import numpy as np

from coupling import compose, driver, station
from vector_field import increments


def test_southward():
    x = driver(np.array([9., 4., -5., -10., -2., np.nan, -7.]), np.arange(1, 7))
    np.testing.assert_allclose(x[:, -1], np.tanh([0., 1., 1., -1.6, 0., 0.]))
    assert (x[4:] == 0).all()
    np.testing.assert_array_equal(x[:, 0], [1, 1, 1, 1, 0, 0])


def test_reversal():
    b = np.zeros((4, 9, 3))
    b[:, :, 0] = np.array([100., 120., 108., 200.])[:, None]
    b[1, 0, 0] = 100.
    b[0, 3:5, 2] = np.nan
    b[1, 6:, 0] = 99.
    k = np.array([2])
    args = (k, np.repeat([20., 40., 60.], 3), 2012)
    real, perm = station(increments(b), *args)
    np.testing.assert_allclose(real[0, :, -1], [2*np.tanh(.6)/3, 0., 0.])
    np.testing.assert_allclose(real[0, :, 0], [1., 1/3, 0.])
    assert (real[0, 1:, 1:] == 0).all()
    b[3] = np.nan
    np.testing.assert_array_equal((real, perm), station(increments(b), *args))


def test_matched_terms():
    rng = np.random.default_rng(23)
    obs = rng.random((10, 3, 6))
    wind = driver(rng.normal(size=11), np.arange(1, 11))
    v = compose(rng.normal(size=(10, 25)), wind, obs)
    for x in v.values():
        assert x.shape == (10, 50)
        np.testing.assert_array_equal(x[:, :47], v['main'][:, :47])
    assert (v['main'][:, 47:] == 0).all()
    for i in range(3):
        np.testing.assert_allclose(v['coupled'][:, 47+i], obs[:, i, 5]*wind[:, 3])
        np.testing.assert_allclose(v['cover'][:, 47+i], obs[:, i, 0]*wind[:, 3])
        np.testing.assert_allclose(v['square'][:, 47+i], obs[:, i, 5]**2)
        np.testing.assert_allclose(v['wind'][:, 47+i], wind[:, 3]*wind[:, (3, 1, 2)[i]])


def test_prefix():
    rng = np.random.default_rng(99)
    delta = rng.normal(size=(25, 12, 3))
    delta[9:15, :2, 2] = np.nan
    lat = np.repeat([25., 45., 69.], 4)
    bz = rng.normal(size=25)
    k = np.arange(2, 25, 2)
    a, b = station(delta, k, lat, 2012)
    assert np.any(a != b)
    for ref, actual in zip((a, b), station(delta[:17], k[:8], lat, 2012), strict=True):
        np.testing.assert_array_equal(ref[:8], actual)
    np.testing.assert_array_equal(driver(bz, k)[:8], driver(bz[:17], k[:8]))


def test_coupling_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'coupling'
    p = pd.read_csv(root/'paired.csv')
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('real', 'perm'), ('main', 'cover', 'square', 'wind'), target='coupled')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.real_coupled-w['real_'+row.reference])-(w.perm_coupled-w['perm_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
