"""Synthetic checks of mass allocation, order and arithmetic edge cases."""
import unittest
import numpy as np

from . import MASS, TOL, audit, redistribute


class RedistributionTests(unittest.TestCase):
    def test_includes_already_crossed_and_recomputes_hit(self):
        self.assertEqual(MASS, ("R", "p0", "E", "F", "remaining"))
        m = np.array([[.25, .125, .125, 0., .5]])
        x = np.array([[.125, .125, .25, .25, .25]])
        z, h, fallback = redistribute(m, x)
        np.testing.assert_allclose(z[0], [1/12, 1/12, 1/6, 1/6, .5], atol=TOL, rtol=0.)
        np.testing.assert_allclose(h, [.25], atol=TOL, rtol=0.)
        self.assertFalse(fallback.any())
        self.assertNotEqual(h[0], x[0, 1] + x[0, 2])

    def test_zero_cases_and_tiny_positive(self):
        none = [0., 0., 0., 0., 1.]
        near = [.125, .125, .5, 0., .25]
        m = np.array([none, none, near, near])
        x = np.array([none, near, none, [0., 1e-310, 0., 0., 1.]])
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            z, h, fallback = redistribute(m, x)
        np.testing.assert_array_equal(fallback, [False, False, True, False])
        np.testing.assert_array_equal(z[:3], m[:3])
        np.testing.assert_array_equal(z[3], [0., .75, 0., 0., .25])
        np.testing.assert_array_equal(h, [0., 0., .625, .75])

    def test_no_fallback_for_bad_probabilities(self):
        empty = np.array([[0., 0., 0., 0., 1.]])
        for bad in (np.nan, np.inf, -1e-12, 1.01, .01):
            x = empty.copy()
            x[0, 0] = bad
            for left, right in ((empty, x), (x, empty)):
                with self.assertRaises(ValueError):
                    redistribute(left, right)
        with self.assertRaises(ValueError):
            redistribute(empty, empty[:, 2:3])
        with self.assertRaises(ValueError):
            redistribute(empty, np.vstack([empty, empty]))
        with self.assertRaises(ValueError):
            audit(empty, np.array([.1]))
        with self.assertRaises(ValueError):
            audit(empty.astype(np.float32))

    def test_sum_tolerance(self):
        a = np.array([[.25, .25, .25, .25, 0.]])
        audit(a)
        a[0, 1] -= .5 * TOL
        audit(a)
        a[0, 1] -= 2. * TOL
        with self.assertRaises(ValueError):
            audit(a)

    def test_ratios_conservation_and_row_independence(self):
        rng = np.random.default_rng(128)
        m = rng.dirichlet(np.ones(5), 97)
        x = rng.dirichlet(np.ones(5), 97)
        before = m.copy(), x.copy()
        z, h, f = redistribute(m, x)
        self.assertFalse(f.any())
        np.testing.assert_array_equal(h, z[:, 1] + z[:, 2])
        np.testing.assert_allclose(z.sum(1), 1., atol=TOL, rtol=0.)
        np.testing.assert_allclose(z[:, :4].sum(1), m[:, :4].sum(1), atol=TOL, rtol=0.)
        for i in range(len(x)):
            q = sum(m[i, :4])
            expected = [q * (v / sum(x[i, :4])) for v in x[i, :4]] + [1. - q]
            np.testing.assert_allclose(z[i], expected, atol=TOL, rtol=0.)
        np.testing.assert_array_equal(m, before[0])
        np.testing.assert_array_equal(x, before[1])
        np.testing.assert_array_equal(redistribute(m[:17], x[:17])[0], z[:17])
        np.testing.assert_allclose(redistribute(m, m)[0], m, atol=TOL, rtol=0.)


if __name__ == "__main__":
    unittest.main()
