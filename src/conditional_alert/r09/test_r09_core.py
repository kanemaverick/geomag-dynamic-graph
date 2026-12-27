"""Synthetic tests for the shared numerical protocol."""
import unittest

import numpy as np

if __package__:
    from . import r09_core as r
else:
    import r09_core as r


class TestRisk(unittest.TestCase):
    def test_calendar(self):
        a = np.array([0., .33, .02, 1.])
        q = a[::-1]
        z = r.design(a, q)
        self.assertEqual(z.shape, (4, 5))
        np.testing.assert_array_equal(z[:, 2], np.minimum(z[:, 0], z[:, 1]))
        np.testing.assert_array_equal(z[1:, 3:], np.diff(z[:, :2], axis=0))
        np.testing.assert_array_equal(z[:3], r.design(a[:3], q[:3]))
        np.testing.assert_array_equal(r.design(a[1:], q[1:])[0, 3:], [0., 0.])
        self.assertFalse(np.array_equal(z[2, 3:], r.design(a[::2], q[::2])[1, 3:]))

    def test_first_passage(self):
        for v in (0., .25, 1.):
            np.testing.assert_array_equal(r.soft([-1, 0, 1, 2, 3, 4, 99], v),
                                          [0., v, 1., 1., 0., 0., 0.])

    def test_fractional_weights(self):
        x = np.zeros((4, 3))
        y = np.array([.25, 0., 1., 0.])
        w = np.array([1., .5, .25, .25])
        m = r.fit_logit(x, y, w)
        np.testing.assert_allclose(r.predict_logit(m, x), np.average(y, weights=w), atol=1e-7)
        np.testing.assert_array_equal(m["coef"][1:], 0.)

    def test_gradient_and_mass(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(4101, 5))
        u = rng.choice([0., .25, 1.], len(x))
        w = rng.choice([1., .5, 1. / 3], len(x))
        m = r.fit_logit(x, u, w)
        err = w * (r.predict_logit(m, x) - u)
        self.assertLessEqual(abs(err.sum()), 1.001e-7)
        np.testing.assert_allclose(x.T @ err, -10. * m["coef"][1:], atol=1.001e-7, rtol=0.)
        rep = r.fit_logit(np.repeat(x, 2, 0), np.repeat(u, 2), np.repeat(w / 2., 2))
        np.testing.assert_allclose(m["coef"], rep["coef"], rtol=0., atol=1.e-10)

    def test_roots_and_failures(self):
        x = np.zeros((2, 1))
        for y in ([0., 0.], [1., 1.], [0., np.nan], [0., 1.1]):
            with self.assertRaises(ValueError):
                r.fit_logit(x, y)
        with self.assertRaises(ValueError):
            r.fit_logit(x, [0., 1.], [0., 1.])
        for a in ([-1.], [np.nan], [1.01], [0., 0.]):
            with self.assertRaises(ValueError):
                r.design(a, [0.])


if __name__ == "__main__":
    unittest.main()
