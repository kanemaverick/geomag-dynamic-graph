"""Exercise path direction, ties, shared support and the decision cutoff."""
import numpy as np

from excursion import excursion, channels, features, rearrange
from vector_field import components, increments


def test_peak():
    d = np.array([[8., -16., 9.], [-1., -2., 1.], [2., 2., 3.], [0., 0., 0.]])
    np.testing.assert_array_equal(excursion(d[..., None])[:, 0], [[8, -7], [-3, 1], [7, 0], [0, 0]])
    np.testing.assert_array_equal(excursion(d[:, ::-1, None])[0, 0], [9., -8.])
    paths = np.zeros((1, 1, 6, 3))
    paths[0, 0, :, 0] = [10., -4., 4., 2., 3., -2.]
    actual = 10*np.sinh(channels(paths)[0, 0])
    np.testing.assert_allclose(actual[1, :, :2], [[3., -2.], [9., -2.], [15., -2.]])
    np.testing.assert_allclose(actual[0, :, :2], [[1., 2.5], [7., 2.75], [13., 25/6]])
    np.testing.assert_allclose(actual[2], abs(actual[1]))


def test_raw_turn():
    phi = np.deg2rad([179., -179.])
    b = np.column_stack((500*np.cos(phi), 500*np.sin(phi), [12., -8.]))[:, None, :]
    d = increments(b)
    np.testing.assert_allclose(d[1, 0], [0., 500*np.pi/90, -20.], atol=1e-10)
    np.testing.assert_array_equal(components(b), np.arcsinh(d/10.))


def test_support_and_clock():
    d = np.random.default_rng(42).normal(size=(18, 9, 3))
    d[1, 0, 0] = np.nan
    d[1, 1, 1] = np.nan
    lat = np.repeat([15, 50, 70], 3)
    k = np.array([6, 7, 8, 11, 12])
    a, b = next(features(d, lat, k, 2015))
    np.testing.assert_allclose(a[0, :, :, 0], 1/3)
    assert (a[1, :, :, 0] == 1).all()
    np.testing.assert_array_equal(a[:, :, :, :3], b[:, :, :, :3])
    assert not a[:, 0, :, 3:].any()
    assert not np.array_equal(a[:, 2], b[:, 2])
    d[12:] = 9999
    for target, parts in zip((a, b), zip(*features(d, lat, k[:4], 2015, chunk=2)), strict=True):
        np.testing.assert_array_equal(target[:4], np.concatenate(parts))


def test_permutation_unit():
    valid = np.array([[True, True, False, True, True]])
    v = np.arange(5*72.).reshape(1, 5, 4, 3, 6)
    v[~valid] = np.nan
    out = rearrange(v, valid, np.random.default_rng(1))
    assert np.isnan(out[~valid]).all()
    assert sorted(map(tuple, v[valid].reshape(4, -1))) == sorted(map(tuple, out[valid].reshape(4, -1)))


def test_excursion_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'excursion'
    p = pd.read_csv(root/'paired.csv')
    a = p[p.model == 'real_mask'].reset_index(drop=True)
    b = p[p.model == 'perm_mask'].assign(model='real_mask').reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('real', 'perm'), ('net', 'reverse'), target='peak')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.real_peak-w['real_'+row.reference])-(w.perm_peak-w['perm_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
