import numpy as np

from innovation import signals
from smoothing import filtered, kernel


def test_matched_moments():
    for sign, peak in [(-1, 1), (1, 0)]:
        w = kernel(sign)
        assert np.all(w > 0) and w.argmax() == peak
        np.testing.assert_allclose([w.sum(), w @ np.arange(3) / w.sum(), w @ w],
                                   [5/6, 2/3, 25/84], atol=1e-14)


def test_gain_and_missing_observation():
    lat = np.repeat([10, 40, 60], 3)
    d = np.tile([2., 2., np.nan], (4, 3))
    d[1, 1::3] = np.nan
    d[2:] = 0.
    z = filtered(*signals(d, lat))
    np.testing.assert_allclose(z['state'][0], 2/3)
    np.testing.assert_allclose(z['fixed'][:, 0], [1., .8, .32, .128])
    for key, sign in [('mid', -1), ('front', 1)]:
        np.testing.assert_allclose(z[key][:, 0], np.r_[2*kernel(sign), 0.])


def test_complete_support_and_prefix():
    lat = np.repeat([10, 40, 60], 3)
    data = np.random.default_rng(42).normal(size=(30, 9))
    full = filtered(*signals(data, lat))
    np.testing.assert_array_equal(full['state'], full['fixed'])
    for key, short in filtered(*signals(data[:10], lat)).items():
        np.testing.assert_array_equal(short, full[key][:10])


def test_reset():
    lat = np.repeat([10, 40, 60], 3)
    d = np.ones((5, 9))
    d[-1] = np.nan
    z = filtered(*signals(d, lat))
    new_year = filtered(*signals(d[-1:], lat))
    for key in ('state', 'fixed', 'front', 'mid'):
        assert z[key][-1].all() and not new_year[key].any()


def test_smoothing_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'smoothing'
    p = pd.read_csv(root/'paired.csv')
    old = pd.read_csv(root.parent/'innovation'/'paired.csv')
    for key in ('real_raw', 'perm_raw', 'real_state', 'perm_state'):
        pd.testing.assert_frame_equal(p[p.model == key].reset_index(drop=True),
                                      old[old.model == key].reset_index(drop=True))
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('real', 'perm'), ('raw', 'state', 'mid', 'front'), target='fixed')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.real_fixed-w['real_'+row.reference])-(w.perm_fixed-w['perm_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
