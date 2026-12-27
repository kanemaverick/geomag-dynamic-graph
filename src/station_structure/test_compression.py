"""Pressure timing, support and interaction controls."""
import numpy as np
from compression import pressure_inputs, augment
from coupling import compose


def test_pulse():
    k = np.arange(2, 6)
    x = np.array([3., 12., 6., 6., 24., 3., 9.])
    a = pressure_inputs(x, k)
    np.testing.assert_allclose(a[:, 3], np.tanh([1., 0., 0., 2.]))
    np.testing.assert_allclose(a[0], [1., np.tanh(2.), -np.tanh(1.), np.tanh(1.)])
    np.testing.assert_allclose(a, pressure_inputs(x[:6]*10., k), atol=1e-14)
    x[6] = np.nan
    np.testing.assert_array_equal(a, pressure_inputs(x, k))


def test_invalid():
    for value in (0., -1., np.nan, np.inf, -np.inf):
        for i in range(3):
            x = np.array([2., 4., 1.])
            x[i] = value
            assert not pressure_inputs(x, np.array([2])).any()
    assert pressure_inputs(np.ones(3), np.array([2]))[0, 0] == 1.


def test_decomposition():
    obs = np.zeros((3, 3, 6))
    obs[:, :, 0] = [1., .25, 1.]
    obs[:, :, 5] = [.5, 0., .2]
    wind = np.array([[1., 0., .5, .5], [1., .5, 0., -.5], [1., 0., .5, .5]])
    old = {}
    for family, a in [('real', obs), ('perm', obs[:, ::-1])]:
        v = compose(np.zeros((3, 25)), wind, a)
        old.update({family+'_'+key: value for key, value in v.items()})
    row = dict(issue=np.array([3, 4, 5]), views=old)
    v = augment(row, np.array([1., 2., 1., 1., np.nan]), np.array([3, 4, 3]))['views']
    assert len(v) == 10
    for x in v.values():
        assert x.shape == (3, 68)
        np.testing.assert_array_equal(x[:, :62], v['real_main'][:, :62])
        np.testing.assert_array_equal(x[0, 47:50], [1, 0, 1])
    np.testing.assert_allclose(v['real_joint'][0, 54:58], np.tanh(1.)*np.array([.5, 0., .2, .5]))
    np.testing.assert_allclose(v['perm_joint'][0, -3:], np.tanh(1.)*np.array([.1, 0., .25]))
    for tag in ('real_', 'perm_'):
        z = v[tag+'joint']
        np.testing.assert_array_equal(z[:, 62:65], v[tag+'signed'][:, 62:65])
        np.testing.assert_allclose(v[tag+'availability'][:, -3:],
                                   z[:, -3:]+v[tag+'attenuated'][:, 62:65], atol=1e-7)
        assert not z[1:, -3:].any()
        assert z[2, 62] > 0 and not v[tag+'attenuated'][2, 62:].any()
        assert (v[tag+'availability'][1, -3:] <= 0).all()


def test_compression_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'compression'
    p = pd.read_csv(root/'paired.csv')
    pd.testing.assert_frame_equal(p[p.model == 'real_main'].reset_index(drop=True),
                                  p[p.model == 'perm_main'].assign(model='real_main').reset_index(drop=True))
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('real', 'perm'), ('main', 'signed', 'availability', 'attenuated'), target='joint')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.real_joint-w['real_'+row.reference])-(w.perm_joint-w['perm_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
