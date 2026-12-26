"""Cross-check both coordinate systems, missing bands and time alignment."""
import numpy as np

from common_field import HELMERT, basis_views, decompose, summarize
from geo_inputs import scales


def test_coordinate_cells():
    np.testing.assert_allclose(HELMERT.T @ HELMERT, np.eye(3), atol=1e-14)
    b = np.arange(18.).reshape(1, 3, 6)
    g = np.arange(6.)[None, :]**2
    q = np.array([[1., .5, .75]])
    v = np.hstack((q, b.reshape(1, -1)))
    full = np.hstack((q, g, np.zeros((1, 12))))
    out = basis_views(dict(vector=v, full=full))
    for raw in out.values():
        np.testing.assert_array_equal(raw[:, :3], q)
    np.testing.assert_allclose(out['rotate'][:, 3:9], np.sqrt(3.)*(np.arange(6.)+6)[None, :])
    np.testing.assert_allclose(out['rotate'][:, 9:15], -6/np.sqrt(2.))
    np.testing.assert_allclose(out['rotate'][:, 15:], -18/np.sqrt(6.))
    np.testing.assert_allclose(out['pool'][:, 3:9], np.sqrt(3.)*g)
    np.testing.assert_array_equal(out['pool'][:, 9:], out['rotate'][:, 9:])
    np.testing.assert_allclose(out['shift'][:, 3:], np.hstack((g-6, g, g+6)))


def test_empty_band():
    x = np.ones((3, 6, 3))
    x[0, 3:] = np.nan
    x[1, 1:] = np.nan
    x[2] = np.nan
    lat = np.repeat([10, 50, 70], 2)
    data = basis_views(decompose(x, lat, summarize(x)[1]))
    for raw in data.values():
        assert not raw[1:, 3:].any()
    assert not data['full'][0, 9:].any()
    np.testing.assert_allclose(data['rotate'][0, 9:15], 1/np.sqrt(2.))
    np.testing.assert_allclose(data['shift'][0, 9:], 2/3)
    np.testing.assert_array_equal(data['pool'][0, :3], [1., .5, 0.])


def test_time_commutation():
    x = np.random.default_rng(42).normal(size=(14, 6, 3))
    x[::3, 1] = np.nan
    lat = np.repeat([10, 50, 70], 2)
    k = np.arange(5, 12)
    src = decompose(x, lat, summarize(x)[1])
    out = basis_views(src)
    pooled = basis_views({v: scales(src[v], k).reshape(-1, 21) for v in ('vector', 'full')})
    for key in out:
        np.testing.assert_allclose(scales(out[key], k).reshape(-1, 21), pooled[key], atol=1e-13)


def test_annual_interactions():
    from pathlib import Path
    import pandas as pd
    from review import common_interactions
    folder = Path(__file__).parent / 'tables' / 'basis'
    p = pd.read_csv(folder/'paired.csv')
    g = pd.read_csv(folder/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    pd.testing.assert_frame_equal(g, common_interactions(p, draws, ('pool', 'shift', 'rotate', 'vector')))
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        k = row.family+'_'
        delta = (w[k+'pool']-w[k+'shift'])-(w[k+'rotate']-w[k+'vector'])
        assert row.total == delta.sum()
        assert (row.min_leave,row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
