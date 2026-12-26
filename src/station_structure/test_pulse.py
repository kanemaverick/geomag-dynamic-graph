import numpy as np
from pulse import shape, projection


def test_ordered_shapes():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(150, 6, 1))
    v = rng.random(x.shape) > .25
    x[~v] = 0
    actual = shape(x, v)
    for z, m, row in zip(x[:, :, 0], v[:, :, 0], actual[:, :, 0]):
        d = [z[i]-z[i+1] if m[i] and m[i+1] else 0 for i in range(5)]
        fall = max([0] + [min(d[p], -d[i]) for p in range(5) for i in range(p)])
        rise = max([0] + [min(d[p], -d[i], d[q]) for p in range(5)
                          for i in range(p) for q in range(i)])
        np.testing.assert_allclose(row, [z[0], fall, rise])


def test_window_order():
    rng = np.random.default_rng(84)
    x = rng.normal(size=(70, 21))
    x[:, :3] = 1.
    sizes = np.array([32, 21, 15])
    k = np.arange(10, 70)
    real = projection(x, sizes, k, 2019)
    shuffled = projection(x, sizes, k, 2019, True)
    np.testing.assert_array_equal(real[:, :, :3], shuffled[:, :, :3])
    np.testing.assert_array_equal(real[:, 0], shuffled[:, 0])
    np.testing.assert_array_equal(shuffled[:26], projection(x[:36], sizes, k[:26], 2019, True))
    assert not np.array_equal(real, shuffled)
