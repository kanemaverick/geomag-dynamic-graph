"""Agreement, participation and exact matching of the previous inputs."""
import numpy as np
from consistency import ratios
from excursion import features


def test_limits():
    x = np.array([[1., 1., 1., 1.], [1., -1., 1., -1.], [4., 0., 0., 0.],
                  [0., 0., 0., 0.], [3., -1., np.nan, np.nan], [1., np.nan, np.nan, np.nan]])
    valid = np.isfinite(x)
    c, e, d = ratios(x[:, :, None, None], valid)
    np.testing.assert_allclose(c.ravel(), [1., 0., 1., 0., .5, 0.])
    np.testing.assert_allclose(e.ravel(), [1., 1., 0., 0., .6, 0.])
    np.testing.assert_allclose(d.ravel(), [1., 0., 0., 0., .3, 0.])
    np.testing.assert_allclose(ratios(-1e-8*x[:, :, None, None], valid), (c, e, d))


def test_matched_views():
    x = np.random.default_rng(42).normal(size=(41, 12, 3))
    x[10:20, :3, 2] = np.nan
    x[15, 5:9, 0] = np.nan
    lat = np.repeat([20., 45., 65.], 4)
    k = np.arange(6, 38)
    prev = next(features(x, lat, k, 2015))
    new = next(features(x, lat, k, 2015, agreement=True))
    for ref, actual in zip(prev, new, strict=True):
        np.testing.assert_array_equal(ref[:, :2], actual[:, :2])
        for i in [2, 3, 4]:
            np.testing.assert_array_equal(actual[:, 1, :, 3::2], actual[:, i, :, 3::2])
            np.testing.assert_array_equal(actual[:, 1, :, :3], actual[:, i, :, :3])
    x[38:] = -999.
    for ref, parts in zip(new, zip(*features(x, lat, k, 2015, chunk=7, agreement=True)), strict=True):
        np.testing.assert_array_equal(ref, np.concatenate(parts))


def test_band_before_rotation():
    x = np.zeros((7, 9, 3))
    x[-1, :, 0] = [1., 1., 1., 10., 0., 0., 1., -1., 0.]
    lat = np.repeat([20., 50., 70.], 3)
    real, _ = next(features(x, lat, np.array([6]), 2015, agreement=True))
    np.testing.assert_allclose(real[0, 4, :, 4], 1/np.sqrt(3.))
    np.testing.assert_allclose(real[0, 4, :, 10], 1/np.sqrt(2.))
    np.testing.assert_allclose(real[0, 4, :, 16], 1/np.sqrt(6.))
    assert np.isfinite(real).all()


def test_agreement_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'agreement'
    p = pd.read_csv(root/'paired.csv')
    a = p[p.model == 'real_mask'].reset_index(drop=True)
    b = p[p.model == 'perm_mask'].assign(model='real_mask').reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('real', 'perm'), ('net', 'direction', 'extent'), target='joint')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.real_joint-w['real_'+row.reference])-(w.perm_joint-w['perm_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
