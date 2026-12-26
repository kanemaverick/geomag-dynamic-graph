import numpy as np
from vector_field import components, permute, statistics


def test_angle_wrap_and_sign():
    deg = np.deg2rad([179., -179., 178.])
    h = np.array([200., 210., 180.])
    data = np.column_stack((h*np.cos(deg), h*np.sin(deg), [1., 5., -4.]))[:, None, :]
    result = 10*np.sinh(components(data)[1:, 0])
    np.testing.assert_allclose(result[:, 0], [10., -30.])
    np.testing.assert_allclose(result[:, 2], [4., -9.])
    np.testing.assert_allclose(result[:, 1], np.deg2rad([2.,-3.])*np.sqrt(h[1:]*h[:-1]))
    rotated = data.copy()
    rotated[:, :, 0], rotated[:, :, 1] = -data[:, :, 1], data[:, :, 0]
    np.testing.assert_allclose(components(data), components(rotated))


def test_joint_support_and_causality():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30,9,3))
    x[:, :, 0] += 300.
    x[10, 0, 2] = np.nan
    x[15, 2, :2] = 0.
    v = components(x)
    assert np.isnan(v[0]).all() and np.isnan(v[10:12,0]).all()
    assert np.isnan(v[15:17,2]).all()
    np.testing.assert_array_equal(components(x[:20]), v[:20])
    moved = permute(v, 2017)
    np.testing.assert_array_equal(permute(v[:20],2017), moved[:20])
    np.testing.assert_array_equal(np.isfinite(v), np.isfinite(moved))
    for a,b in zip(v,moved):
        triples = lambda row: sorted(map(tuple,row[np.isfinite(row).all(axis=1)]))
        assert triples(a) == triples(b)


def test_equal_coverage():
    rng = np.random.default_rng(28)
    v = rng.normal(size=(20,9,3))
    v[3:7, :4] = np.nan
    args = (np.arange(9)*10, np.arange(9)*30, np.arange(20).astype('datetime64[h]'), np.arange(5,20))
    for values in (v,permute(v,2015)):
        views = statistics(values,*args)
        for block in views.values():
            assert np.isfinite(block).all()
            np.testing.assert_array_equal(block[:, :, :3], views['mask'][:, :, :3])
        assert not views['mask'][:, :, 3:].any()
        for b in range(3):
            s = 3+6*b
            for i,key in enumerate(('length','turn','down')):
                np.testing.assert_array_equal(views['vector'][:,:,s+i*2:s+i*2+2], views[key][:,:,s:s+2])
