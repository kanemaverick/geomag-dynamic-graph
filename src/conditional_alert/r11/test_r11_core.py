"""Synthetic tests of full-clock design, ordered pair loss and exact no-pair reduction."""
import unittest
import numpy as np
if __package__:
    from . import r11_core as c
else:
    import r11_core as c


class RankingKernel(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1., 0.], [2., .1], [-1., 2.], [0., .3], [3., 1.]])
        self.y = c.soft([1, 0, 3, 99, 2])
        self.w = np.ones(5)
        self.b = np.array([-.5, .2, -.3])
        self.pair = ([0, 0, 4], [1, 2, 1], [1., 2., 4.])

    def test_calendar(self):
        a = np.arange(6.) / 10
        q = a[::-1]
        W = np.zeros((6, 29))
        W[:, 14], W[:, 15] = np.arange(6.), 2.
        f = c.design(a, q)
        x = c.design8(a, q, W)
        self.assertEqual(x.shape, (6, 8))
        np.testing.assert_array_equal(x[:, :5], f)
        np.testing.assert_array_equal(x[:3, 5:7], np.zeros((3, 2)))
        np.testing.assert_array_equal(x[3:, 5:7], f[3:, :2] - f[:-3, :2])
        np.testing.assert_array_equal(x[:, -1], np.tanh((3 * np.arange(6.) - 2.) / 10))
        for t in range(1, 7):
            pre = c.design8(a[:t], q[:t], W[:t])
            np.testing.assert_array_equal(pre, x[:t])

    def test_unobserved_future(self):
        W = np.zeros((5, 29))
        a = np.full(5, .3)
        f = c.design8(a, a, W)
        a[-1], W[-1, 14] = .9, 100.
        np.testing.assert_array_equal(c.design8(a, a, W)[:-1], f[:-1])

    def test_no_pairs(self):
        baseline = c.fit_logit(self.x, self.y)
        empty = c.fit_logit(self.x, self.y, self.w, ([], [], []))
        np.testing.assert_array_equal(empty["coef"], baseline["coef"])
        self.assertLessEqual(empty["gradient_inf"], 1.e-7)

    def test_no_pair_intercept(self):
        r = (self.x, self.y, self.w, self.b)
        old, g0, h0 = c.objective(*r)
        val, g, h = c.objective(*r, pairs=self.pair)
        delta = sum(w * np.log1p(np.exp(-((self.x[i]-self.x[j]) @ self.b[1:])))
                    for i, j, w in zip(*self.pair))
        self.assertAlmostEqual(val - old, delta, places=12)
        self.assertEqual(val, c.objective(*r, full=False, pairs=self.pair))
        self.assertEqual(g[0], g0[0])
        np.testing.assert_array_equal(h[:, 0], h0[:, 0])
        np.testing.assert_array_equal(h[0], h0[0])

    def test_derivatives(self):
        def obj(beta):
            return c.objective(self.x, self.y, self.w, beta, pairs=self.pair)
        _, g, h = obj(self.b)
        eps = 1.e-5
        for i, d in enumerate(eps * np.eye(3)):
            hi, lo = obj(self.b + d), obj(self.b - d)
            self.assertAlmostEqual((hi[0] - lo[0]) / (2 * eps), g[i], places=7)
            np.testing.assert_allclose((hi[1] - lo[1]) / (2 * eps), h[:, i],
                                       rtol=1.e-7, atol=1.e-8)
        self.assertTrue((np.linalg.eigvalsh(h) > 0).all())

    def test_large_pair_batch(self):
        pairs = tuple(np.tile(v, 1400) for v in self.pair)
        dense = (self.pair[0], self.pair[1], np.asarray(self.pair[2]) * 1400.)
        for beta in (self.b, np.array([100., -50., 25.])):
            for p, q in zip(*(c.objective(self.x, self.y, self.w, beta, pairs=v)
                              for v in (pairs, dense))):
                np.testing.assert_allclose(p, q, rtol=1.e-11, atol=1.e-9)

    def test_direction(self):
        x = np.array([[-1.], [1.]])
        y = np.array([.5, .5])
        for pos, neg in [(0, 1), (1, 0)]:
            model = c.fit_logit(x, y, pairs=([pos], [neg], [3.]))
            p = c.predict_logit(model, x)
            self.assertLessEqual(model["gradient_inf"], 1.e-7)
            self.assertGreater(p[pos], p[neg])
            self.assertAlmostEqual(model["coef"][0], 0.)

    def test_bad_rows(self):
        for bad in (([1], [1], [1]), ([-1], [0], [1]), ([1], [5], [1]),
                    ([2.1], [1], [1]), ([1], [0], [0]), ([1], [0], [np.nan]),
                    ([1], [], [1])):
            with self.assertRaises(ValueError):
                c.fit_logit(self.x, self.y, pairs=bad)
        with self.assertRaises(ValueError):
            c.design8([0.], [0.], np.zeros((2, 29)))


if __name__ == "__main__":
    unittest.main()
