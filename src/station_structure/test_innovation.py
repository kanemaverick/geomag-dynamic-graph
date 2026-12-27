import numpy as np

from innovation import signals, update, scramble, scales, station_delta


def test_decay_gap_and_restart():
    y = np.array([[2.], [np.nan], [1.], [0.]])
    q = np.array([[1.], [.1], [.5], [1.]])
    x, e = update(y, q)
    np.testing.assert_allclose(x.ravel(), [1., .8, .73, .292])
    np.testing.assert_allclose(e.ravel(), [2., 0., .36, -.584])
    np.testing.assert_array_equal(update(y[2:], q[2:])[1][0], [1.])


def test_two_station_minimum_and_boundary_latitudes():
    d = np.array([[1., 3., 4., np.inf, -1., -3.], [np.nan]*6])
    mask, c = signals(d, np.array([0, 39, -40, 59, -60, 75]))
    np.testing.assert_array_equal(mask[0], [1, .5, 1, 1, 0, 1])
    np.testing.assert_array_equal(c['raw'][0], [2, 0, -2])
    np.testing.assert_array_equal(c['state'][1], [.8, 0, -.8])
    assert not c['innovation'][1].any() and not mask[1].any()


def test_prefix_and_hourly_permutation():
    lat = np.arange(9)*10
    d = np.arange(90, dtype=float).reshape(10, 9)
    d[3, 5:] = np.nan
    a = scramble(d, 52)
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(d))
    np.testing.assert_array_equal(np.sort(a, axis=1), np.sort(d, axis=1))
    for values, prefix in [(a, scramble(d[:7], 52)), (d, d[:7])]:
        for name, s in signals(values, lat)[1].items():
            np.testing.assert_array_equal(s[:7], signals(prefix, lat)[1][name])


def test_adjacent_horizontal_magnitudes_and_clock():
    field = np.zeros((8, 1, 3))
    field[1, 0] = [6, 8, 100]
    field[2, 0] = np.nan
    d = station_delta(field)
    assert np.isnan(d[[0, 2, 3]]).all() and d[1, 0] == np.arcsinh(1.)
    np.testing.assert_allclose(scales(np.arange(8)[:, None], np.array([6])).ravel(),
                               [6., 4.5, 2.])


def test_innovation_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'innovation'
    p = pd.read_csv(root/'paired.csv')
    pd.testing.assert_frame_equal(p[p.model == 'real_base'].reset_index(drop=True),
                                  p[p.model == 'perm_base'].assign(model='real_base').reset_index(drop=True))
    pd.testing.assert_frame_equal(p[p.model == 'real_mask'].reset_index(drop=True),
                                  p[p.model == 'perm_mask'].assign(model='real_mask').reset_index(drop=True))
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('real', 'perm'), ('base', 'mask', 'raw', 'state'), target='innovation')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.real_innovation-w['real_'+row.reference])-(w.perm_innovation-w['perm_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
