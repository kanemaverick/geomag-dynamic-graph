"""Deterministic, synthetic checks. All arrays are constructed in memory."""
from decimal import Decimal, localcontext
import unittest

import numpy as np
from conditional_alert.r04.joint_path import EmpiricalPaths, fit
from . import BETA, conservative, count_by_year, pool


def precise(row, sizes):
    with localcontext() as ctx:
        ctx.prec = 70
        total = sum(Decimal(int(n)) * (-8 * Decimal.from_float(float(r))).exp()
                    for r, n in zip(row, sizes))
        return float(-(total / int(sum(sizes))).ln() / 8)


class YearMixTests(unittest.TestCase):
    def test_constant_and_exact_zero(self):
        values = np.array([0., 1e-22, .1, 1/3, .7, 1.])
        for widths in ([3], [3, 5, 23]):
            p = np.repeat(values[:, None], len(widths), axis=1)
            np.testing.assert_array_equal(conservative(p, widths), values)
        self.assertEqual(BETA, 8.)

    def test_extreme_and_near_equal(self):
        a = np.array([[0., 1.], [1., 0.], [0., 1e-22], [.5, .5+2**-52],
                      [.99999999999, 1.], [1e-12, 1e-9]])
        for sizes in ([1, 100000], [1, 1], [8000, 7999]):
            v = conservative(a, sizes)
            self.assertTrue((v >= a.min(1)).all())
            self.assertTrue((v <= np.average(a, weights=sizes, axis=1) + 2e-16).all())
            np.testing.assert_allclose(v, [precise(row, sizes) for row in a], atol=0, rtol=2e-15)

    def test_repeat_and_split(self):
        a = np.array([[.25, .75], [.75, .125], [0., 1.]])
        v = conservative(a, [4, 8])
        for b, sizes in ((a, [8, 16]), (np.tile(a, (1, 2)), [4, 8, 4, 8]),
                         (a[:, [0, 0, 1]], [1, 3, 8]), (a[:, ::-1], [8, 4])):
            np.testing.assert_allclose(v, conservative(b, sizes), atol=3e-16, rtol=0.)
        extra = conservative(a[:, [0, 1, 1]], [4, 8, 8])
        self.assertGreater(extra[0], v[0])
        self.assertLess(extra[1], v[1])

    def test_dispersion_can_reverse_order(self):
        a = np.array([[0., .9], [.33, .33]])
        scores = conservative(a, [100, 100])
        self.assertGreater(a[0].mean(), a[1].mean())
        self.assertLess(scores[0], scores[1])

    def test_all_patterns_equality_and_first_only(self):
        bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
        residual = np.where(bits, -50., np.nextafter(-50., np.inf))
        c, n = count_by_year(residual, np.repeat([2000, 2001], [5, 11]),
                             [2000, 2001], np.zeros((1, 4)))
        q = pool(c, n, np.ones((1, 16), dtype=int))
        np.testing.assert_array_equal(q.rates, [[1/5, 2/11]])
        np.testing.assert_array_equal(q.joint, [[8/16, 4/16, 2/16, 1/16, 1/16]])
        np.testing.assert_array_equal(q.marginals, [[8, 8, 8, 8]])
        self.assertAlmostEqual(q.score[0], precise(q.rates[0], n), places=15)

    def test_one_fit_all_clocks(self):
        rng = np.random.default_rng(413)
        y = np.repeat([2000, 2001, 2002], [257, 521, 73])
        x = rng.standard_normal((len(y), 6))
        fitted = fit(x, rng.normal(size=(len(y), 4)))
        mu = fitted.absolute_mean(x[:271], rng.normal(-50., 2., 271))
        ref = EmpiricalPaths(fitted.residual).forecast(mu)
        c, n = count_by_year(fitted.residual, y, [2000, 2001, 2002], mu)
        q = pool(c, n, ref.pattern_counts)
        np.testing.assert_array_equal(q.joint, ref.joint)
        for j, yr in enumerate(np.unique(y)):
            hits = mu[:, None, :] + fitted.residual[y == yr] <= -50.
            pattern = hits @ np.array([1, 2, 4, 8])
            hist = np.array([np.bincount(a, minlength=16) for a in pattern])
            np.testing.assert_array_equal(c[:, j, :], hist)
        self.assertTrue((q.score <= q.mean).all())
        self.assertTrue((q.score >= q.rates.min(axis=1)).all())

    def test_first_discrepancy_including_non_early_cells(self):
        c = np.ones((5, 2, 16), dtype=np.int32)
        ref = c.sum(1)
        ref[-1, 15] -= 1
        ref[-1, 1] += 1
        with self.assertRaisesRegex(ValueError, "row 4 pattern 1"):
            pool(c, [16, 16], ref)
        with self.assertRaises(ValueError):
            pool(c, [17, 15], c.sum(1))
        with self.assertRaises(ValueError):
            pool(c.astype(float), [16, 16], c.sum(1))

    def test_missing_year_and_bad_values(self):
        for bad in ([1, 0], [1.5, 2], [-1, 2], [1]):
            with self.assertRaises(ValueError):
                conservative([[.2, .5]], bad)
        for rate in (-.01, np.inf, np.nan, 1.0001):
            with self.assertRaises(ValueError):
                conservative([[.4, rate]], [1, 2])
        for origin, expected in (([0, 2], [0, 1, 2]), ([0, 2], [0, 2]),
                                 ([1, 0], [0, 1]), ([1, 2], [0, 1])):
            with self.assertRaises(ValueError):
                count_by_year(np.zeros((2, 4)), origin, expected, np.zeros((1, 4)))
