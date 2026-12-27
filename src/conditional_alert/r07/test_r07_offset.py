"""Synthetic checks of the fixed-baseline logistic adjustment."""
import unittest
import numpy as np
if __package__:
    from . import r07_offset as o
else:
    import r07_offset as o


class OffsetTests(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(42)
        self.z = gen.normal(size=4115)
        self.x = gen.normal(size=(4115, 9))
        self.y = (self.x[:, 0] + self.z > 1.).astype(float)

    def test_derivatives(self):
        b = np.linspace(-.9, .8, 9)
        z, x, y = self.z, self.x, self.y
        v, g, h = o._objective(z, x, y, b)
        self.assertAlmostEqual(v, np.logaddexp(0., (1.-2.*y)*(z+x@b)).sum()+5.*b@b, places=9)
        for i, d in enumerate(1e-5*np.eye(9)):
            a = o._objective(z, x, y, b+d)
            t = o._objective(z, x, y, b-d)
            self.assertAlmostEqual(g[i], (a[0]-t[0])/2e-5, places=5)
            np.testing.assert_allclose(h[:, i], (a[1]-t[1])/2e-5, rtol=1e-6, atol=1e-6)

    def test_stationarity_and_fixed_baseline(self):
        z = self.z.copy()
        fit = o.fit_offset(z, self.x, self.y)
        b = fit['coef']
        self.assertEqual(b.shape, (9,))
        v = o.adjust(z, o.shift(fit, self.x), False)
        p = 1. / (1. + np.exp(-v))
        self.assertLessEqual(np.abs(self.x.T@(p-self.y)+10.*b).max(), 1.001e-7)
        np.testing.assert_array_equal(self.z, z)
        np.testing.assert_allclose(v, z+self.x@b, atol=1e-13)

    def test_no_intercept(self):
        fit = o.fit_offset(self.z, np.zeros_like(self.x), self.y)
        np.testing.assert_array_equal(fit['coef'], np.zeros(9))
        self.assertEqual(fit['steps'], 0)

    def test_caps_and_equality(self):
        z = np.array([-4., 0., 0., 1., 5.])
        d = np.array([-50., -o.LIMIT, 0., o.LIMIT, 50.])
        np.testing.assert_allclose(np.exp(o.adjust(z, d)-z), [.5, .5, 1., 2., 2.])
        np.testing.assert_array_equal(o.adjust(z, d, False), z+d)

    def test_no_later_rows(self):
        b = dict(coef=np.arange(9.))
        d = o.shift(b, self.x)
        self.x[38:] = 0.
        np.testing.assert_array_equal(o.shift(b, self.x)[:38], d[:38])

    def test_invalid_folds(self):
        for y in (self.y[:-1], np.zeros_like(self.y), self.y+1.):
            with self.assertRaises(ValueError):
                o.fit_offset(self.z, self.x, y)
        with self.assertRaises(ValueError):
            o.fit_offset(self.z, self.x[:, :-1], self.y)
        with self.assertRaises(ValueError):
            o.adjust(self.z, self.z[:-1])
        self.x[8, 7] = np.nan
        with self.assertRaises(ValueError):
            o.fit_offset(self.z, self.x, self.y)


if __name__ == "__main__":
    unittest.main()
