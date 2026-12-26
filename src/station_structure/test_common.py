import numpy as np
from common_field import summarize, decompose
from vector_field import permute


def test_band_contrasts_and_support():
    lat = np.array([10,30,40,-45,60,80])
    x = np.broadcast_to(np.array([1.,3.,5.,7.,9.,11.])[None,:,None], (4,6,3)).copy()
    x[1,5] = np.nan
    x[2,0] = np.nan
    x[3] = np.nan
    n, g = summarize(x)
    assert n.tolist() == [6,5,5,0]
    np.testing.assert_array_equal(g[0], np.full(6,6.))
    views = decompose(x,lat,g)
    s = views['full']
    np.testing.assert_allclose(s[:2,9:15], -4/np.sqrt(2))
    np.testing.assert_allclose(s[0,15:], -12/np.sqrt(6))
    assert not s[1,15:].any() and not s[2,9:].any() and not s[3].any()
    assert not views['mask'][:,3:].any()
    assert not views['contrast'][:,3:9].any()
    assert not views['common'][:,9:].any()


def test_preserve_network_and_prefix():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90,9,3))
    x[3:12,0] = np.nan
    lat = np.arange(9)*10
    g = summarize(x)[1]
    moved = permute(x,2017)
    np.testing.assert_allclose(g, summarize(moved)[1])
    v = decompose(x,lat,g)
    p = decompose(moved,lat,g)
    assert not np.array_equal(v['contrast'], p['contrast'])
    np.testing.assert_array_equal(v['full'][:,:9], p['full'][:,:9])
    np.testing.assert_array_equal(v['common'], p['common'])
    np.testing.assert_array_equal(v['full'][:15],decompose(x[:15],lat,summarize(x[:15])[1])['full'])


def test_uniform_field():
    x = np.ones((12,9,3))
    x[:,:,0] *= -1
    v = decompose(x,np.arange(9)*10,summarize(x)[1])
    assert not v['contrast'][:,3:].any()
    np.testing.assert_array_equal(v['common'],v['full'])
    np.testing.assert_array_equal(v['common'][0,3:9],[-1,1,1,1,1,1])


def test_annual_interactions():
    from pathlib import Path
    import pandas as pd
    from review import common_interactions
    folder = Path(__file__).parent / 'tables' / 'common'
    p = pd.read_csv(folder/'paired.csv')
    g = pd.read_csv(folder/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    pd.testing.assert_frame_equal(g, common_interactions(p, draws))
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        k = row.family+'_'
        delta = (w[k+'full']-w[k+'common'])-(w[k+'contrast']-w[k+'mask'])
        assert row.total == delta.sum()
        assert (row.min_leave,row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
        np.testing.assert_array_equal(w.real_common, w.perm_common)
        np.testing.assert_array_equal(w.real_mask, w.perm_mask)
