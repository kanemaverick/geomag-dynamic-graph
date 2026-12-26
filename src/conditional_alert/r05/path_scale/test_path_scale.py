"""Synthetic tests of error fitting, path membership and binary64 crossings."""
import unittest

import numpy as np
from conditional_alert.r04.joint_path import EmpiricalPaths, early, fit
from .core import (
    ScaledPaths, LOG_BOUND, PENALTY, fit_scale, bounded_scale, direct_counts, standardize,
)


def sample():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(525, 9))
    u = np.column_stack((abs(x[:, 0]), x[:, 2], x[:, 4]))
    y = x[:, :4] + rng.normal(size=(len(x), 4)) * (1 + u[:, :1])
    return u, fit(x, y).residual


class TestScale(unittest.TestCase):
    def test_loss_equations_and_no_query_fit(self):
        u, r = sample()
        f = fit_scale(u, r)
        a = np.column_stack((np.ones(len(u)), u))
        penalty = len(u) * PENALTY * np.diag([0., 1., 1., 1.])
        b = np.linalg.solve(a.T @ a + penalty, a.T @ np.log1p(abs(r)))
        np.testing.assert_allclose(np.vstack((f.intercept, f.coef)), b, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(f.centered(u).mean(0), 0., atol=1e-12)
        before = f.predict(u)
        later = u.copy()
        later[-3:] = 1.e6
        np.testing.assert_array_equal(before[:-3], f.predict(later)[:-3])
        self.assertLess(max(f.error, f.intercept_error), 1.e-10)

    def test_flat_inputs_clipping_and_positive_domain(self):
        u, r = sample()
        g = np.ones_like(u)
        f = fit_scale(g, r)
        np.testing.assert_allclose(f.predict(u), 1., atol=2.e-14)
        z = np.array([[-1.e4, -LOG_BOUND, LOG_BOUND, 1.e4]])
        np.testing.assert_array_equal(bounded_scale(z), [[.5, .5, 2., 2.]])
        for bad in [0., .49, 2.01, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                ScaledPaths(r, np.full_like(r, bad))
        with self.assertRaises(ValueError):
            fit_scale(u, r[:-1])

    def test_unit_counts_and_score(self):
        u, r = sample()
        m = u[:91, :1] + np.array([-48., -49., -51., -52.])
        a = EmpiricalPaths(r).forecast(m)
        b = ScaledPaths(r, np.ones_like(r)).forecast(m, np.ones_like(m))
        for k in ("pattern_counts", "marginal_counts", "joint"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
        np.testing.assert_array_equal(early(a.joint), early(b.joint))

    def test_query_blocks_against_every_pair(self):
        u, r = sample()
        f = fit_scale(u, r)
        s, q = f.predict(u), f.predict(u[:69])
        m = np.full((len(q), 4), -50.) + u[:len(q), :1]
        oracle = direct_counts(r, s, m, q)
        for stride, size in [(9, 1), (64, 13), (256, 64), (700, 200)]:
            p = ScaledPaths(r, s, stride=stride).forecast(m, q, batch=size)
            np.testing.assert_array_equal(p.pattern_counts, oracle)

    def test_equality_neighbors_and_absolute_operation_order(self):
        m = np.array([[-50., np.nextafter(-50., -np.inf), np.nextafter(-50., np.inf), -50.]])
        r = np.array([[0., 0., 0., 1.e-15], [1.e6, 1.e6, -1.e6, -1.e6],
                      [-1.e6, -1.e6, 1.e6, 1.e6], [1.e6, 1.e6, 1.e6, 1.e6]])
        sf = np.ones_like(r) * [2., .5, 2., .5]
        sq = np.array([[.5, 2., .5, .5]])
        actual = ScaledPaths(r, sf, stride=2).forecast(m, sq, batch=1)
        self.assertEqual(actual.pattern_counts[0, 11], 1)
        self.assertEqual(actual.pattern_counts[0, 12], 1)
        self.assertEqual(actual.pattern_counts[0, 3], 1)
        self.assertEqual(actual.pattern_counts[0, 0], 1)
        self.assertEqual(early(actual.joint)[0], .25)
        np.testing.assert_array_equal(actual.pattern_counts, direct_counts(r, sf, m, sq))

    def test_no_recentering_and_mean_shift(self):
        r = np.array([[-2., -2., -2., -2.], [2., 2., 2., 2.]])
        s = np.array([[.5, 2., .5, 2.], [2., .5, 2., .5]])
        bank = ScaledPaths(r, s)
        np.testing.assert_array_equal(bank.mean_raw, np.zeros(4))
        np.testing.assert_array_equal(bank.mean_standardized, [-1.5, 1.5, -1.5, 1.5])
        np.testing.assert_array_equal(bank.mean_shift(s), [(standardize(r, s)*v).mean(0) for v in s])
        self.assertEqual(bank.n, 2)

    def test_whole_rows_not_independent_columns(self):
        r = np.array([[-1., -1., -1., -1.], [1., 1., 1., 1.]])
        sf, q, m = np.ones_like(r), np.ones((1, 4)), np.full((1, 4), -50.)
        a = ScaledPaths(r, sf).forecast(m, q)
        shifted = r.copy()
        shifted[:, 2] *= -1
        b = ScaledPaths(shifted, sf).forecast(m, q)
        np.testing.assert_array_equal(a.marginal_counts, b.marginal_counts)
        self.assertEqual(early(a.joint)[0], 0.)
        self.assertEqual(early(b.joint)[0], .5)
        np.testing.assert_array_equal(ScaledPaths(r[::-1], sf).forecast(m, q).joint, a.joint)


if __name__ == "__main__":
    unittest.main()
