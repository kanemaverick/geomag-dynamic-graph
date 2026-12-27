"""Synthetic boundary and numerical checks for four magnetic-longitude sectors."""
import unittest
import numpy as np
try:
    from . import r08_core as core
except ImportError:
    import r08_core as core


class Regions(unittest.TestCase):
    def setUp(self):
        self.g = np.full(68, -1)
        self.g[:8] = np.repeat(np.arange(4), 2)
        self.x = np.zeros((3, 68))
        self.x[0, :8] = [1., -3., -2., -4., -1., -3., 1., 5.]
        self.x[1, :8] = [1., -1., -2., -4., -1., -3., 1., 5.]
        self.x[2, :8] = -np.repeat([1., 3., 4., 5.], 2)
        self.ok = np.ones_like(self.x, dtype=bool)

    def test_degree_boundaries(self):
        lat = np.zeros(68)
        lat[6:9] = [-40., 40., -39.99]
        lon = np.zeros(68)
        lon[:9] = [0., 90., 180., 270., 360., -1., 180., 90., -90.]
        np.testing.assert_array_equal(core.regions(lat, lon)[:9], [0, 1, 2, 3, 0, 3, -1, -1, 3])

    def test_even_medians_and_tie(self):
        a = core.reduce_sectors(self.x, self.ok, self.g)
        np.testing.assert_array_equal(a['d'][0], [1., 3., 2., -3.])
        np.testing.assert_array_equal(a['Q'], [1., 0., 3.])
        np.testing.assert_array_equal(a['Q4'], [0., 0., 1.])
        np.testing.assert_array_equal(a['P'], [1.5, 1., 3.5])

    def test_unavailable_and_invalid(self):
        self.ok[0, 0] = False
        self.x[1, 2] = np.nan
        self.x[2, 7] = -np.inf
        a = core.reduce_sectors(self.x, self.ok, self.g)
        for k in ('I', 'P', 'Q', 'Q4'):
            self.assertFalse(a[k].any())
        np.testing.assert_array_equal(a['counts'].sum(axis=1), [7, 7, 7])

    def test_odd_and_unequal(self):
        self.g[8:11] = 0
        self.x[0, 8:11] = [-11., -7., -4.]
        self.x[:, 11:] = 1.e8
        a = core.reduce_sectors(self.x, self.ok, self.g)
        self.assertEqual(a['d'][0, 0], 4.)
        self.assertEqual(a['P'][0], 3.)
        self.assertEqual(a['Q'][0], 2.)

    def test_empty_rows_and_empty_region(self):
        a = core.reduce_sectors(self.x[:0], self.ok[:0], self.g)
        self.assertEqual(a['counts'].shape, (0, 4))
        b = core.reduce_sectors(self.x, self.ok, np.zeros(68))
        self.assertFalse(b['I'].any())

    def test_future_and_masks(self):
        a = core.reduce_sectors(self.x, self.ok, self.g)
        self.x[1:, :] = -999.
        self.ok[1:, 0] = False
        b = core.reduce_sectors(self.x, self.ok, self.g)
        for k in a:
            np.testing.assert_array_equal(a[k][0], b[k][0])

    def test_scale_and_fallback(self):
        v = [0., np.e - 1., 10.]
        s = core.scale(v, [1, 1, 0])
        self.assertAlmostEqual(s, 1. / np.sqrt(2.))
        x = core.column([0., np.expm1(20.), 10.], [1, 1, 0], s)
        np.testing.assert_array_equal(x, [0., 8., 0.])
        np.testing.assert_array_equal(core.matrix([1, 1, 0], x), [[1, 0], [1, 8], [0, 0]])

    def test_scale_degeneracy(self):
        for v, i in [([1.], [0]), ([1.e-10], [1]), ([], [])]:
            self.assertEqual(core.scale(v, i), 0.)
            self.assertFalse(core.column(v, i, 0.).any())

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            core.regions(np.zeros(68), [np.nan] * 68)
        with self.assertRaises(ValueError):
            core.reduce_sectors(self.x[:, :2], self.ok, self.g)
        with self.assertRaises(ValueError):
            core.matrix([2], [1.])

    def test_offset_equation(self):
        rng = np.random.default_rng(128)
        z = rng.normal(size=4111)
        y = rng.integers(0, 2, len(z))
        for p in (2, 3, 4):
            x = rng.normal(size=(len(z), p))
            x[:10] = 0.
            fit = core.fit_offset(z, x, y)
            shift = core.shift(fit, x)
            err = 1. / (1. + np.exp(-z - shift)) - y
            self.assertLessEqual(np.max(abs(x.T @ err + 10. * fit['coef'])), 1.0001e-7)
            np.testing.assert_array_equal(core.adjust(z, shift)[:10], z[:10])

    def test_one_class(self):
        with self.assertRaises(ValueError):
            core.fit_offset([0., 1.], np.zeros((2, 2)), [1, 1])

    def test_score_only_clipping(self):
        z = np.zeros(3)
        delta = np.array([-4., 0., 9.])
        np.testing.assert_array_equal(core.adjust(z, delta), [-np.log(2.), 0., np.log(2.)])
        np.testing.assert_array_equal(core.adjust(z, delta, False), delta)


if __name__ == '__main__':
    unittest.main()
