"""Pure synthetic checks. All data are generated in memory."""
import inspect
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from . import (
    ALPHA, LIMIT, STATES, TOL, EmpiricalPaths, Fit, audit, early, fit,
    fit_pseudo, probabilities, pseudo_raw, training_paths, transform_pseudo, view_x,
)


def enumerate_paths(residual, means):
    """Slow direct enumeration, without sorted prefixes or packed bit sets."""
    hist, first, columns = [], [], []
    for mu in means:
        crosses = (mu + residual) <= LIMIT
        hist.append(np.bincount(crosses @ np.array([1, 2, 4, 8]), minlength=16))
        columns.append(crosses.sum(0))
        first.append(np.bincount(np.argmax(np.column_stack(
            (crosses, np.ones(len(crosses), bool))), axis=1), minlength=5))
    return np.asarray(hist), np.asarray(first) / len(residual), np.asarray(columns)


class JointPathTests(unittest.TestCase):
    def test_equal_limit_multiple_and_none(self):
        mu = np.full((1, 4), -50.)
        residual = np.array([[0., -1., 0., -2.], [2., 0., -2., 1.],
                             [1., 1., 0., -1.], [1., 1., 1., 0.],
                             [1., 1., 1., 1.]])
        p = EmpiricalPaths(residual).forecast(mu)
        self.assertEqual(STATES, (-1, 0, 1, 2, None))
        np.testing.assert_array_equal(p.joint, np.full((1, 5), .2))
        np.testing.assert_array_equal(p.marginal_counts, [[1, 2, 3, 3]])
        np.testing.assert_array_equal(early(p.joint), [.4])
        for r, expected in ((1., [0., 0., 0., 0., 1.]), (0., [1., 0., 0., 0., 0.])):
            z = EmpiricalPaths(np.full((7, 4), r)).forecast(mu)
            np.testing.assert_array_equal(z.joint, [expected])
            np.testing.assert_array_equal(z.independent, [expected])

    def test_same_marginals_different_dependence(self):
        # Only the pairing of the first and third residual coordinates changes.
        a = np.array([[-1., 1., -1., 1.], [1., 1., 1., 1.]])
        b = a.copy()
        b[:, 2] = b[::-1, 2]
        mu = np.full((1, 4), -50.)
        p, q = (EmpiricalPaths(r).forecast(mu) for r in (a, b))
        np.testing.assert_array_equal(p.marginal_counts, q.marginal_counts)
        np.testing.assert_array_equal(p.independent, q.independent)
        np.testing.assert_array_equal(p.independent, [[.5, 0., .25, 0., .25]])
        self.assertEqual(early(p.joint).item(), 0.)
        self.assertEqual(early(q.joint).item(), .5)

    def test_block_invariance_against_enumeration(self):
        rng = np.random.default_rng(550)
        r = rng.integers(-15, 16, (1031, 4)).astype(float)
        mu = rng.integers(-67, -32, (143, 4)).astype(float)
        expected, first, margins = enumerate_paths(r, mu)
        for stride, batch in ((7, 19), (256, 128), (1031, 12)):
            p = EmpiricalPaths(r, stride=stride).forecast(mu, batch=batch)
            np.testing.assert_array_equal(p.pattern_counts, expected)
            np.testing.assert_array_equal(p.joint, first)
            np.testing.assert_array_equal(p.marginal_counts, margins)
            at_risk = np.ones(len(mu))
            for j in range(4):
                rate = margins[:, j] / len(r)
                np.testing.assert_array_equal(p.independent[:, j], at_risk * rate)
                at_risk *= 1. - rate
            np.testing.assert_array_equal(p.independent[:, 4], at_risk)
            self.assertLessEqual(audit(p.joint), TOL)
            self.assertLessEqual(audit(p.independent), TOL)
        p = EmpiricalPaths(r[::-1]).forecast(mu[:7])
        np.testing.assert_array_equal(p.pattern_counts, expected[:7])

    def test_reconstruct_before_compare(self):
        mu = np.full((1, 4), -50.)
        # This positive residual rounds back to exactly -50 on addition.
        tiny = np.spacing(50.) / 4.
        r = np.array([[tiny, 1., 1., 1.], [4. * tiny, 1., 1., 1.]])
        self.assertEqual(-50. + tiny, -50.)
        p = EmpiricalPaths(r).forecast(mu)
        self.assertEqual(p.joint[0, 0], .5)
        np.testing.assert_array_equal(p.pattern_counts, enumerate_paths(r, mu)[0])

    def test_label_clock_and_year_end(self):
        n = 75
        t = np.arange(61, n - 2)
        d = np.arange(len(t), dtype=float) - 20.
        z = d + 1.
        ok = t != 62
        idx, y = training_paths(t, ok, t + 4 < n, d, z, n)
        self.assertEqual(t[idx[-1]], n - 6)
        self.assertEqual(t[-1], n - 3)
        self.assertNotIn(62, t[idx])
        np.testing.assert_array_equal(y, np.tile([1., 2., 3., 4.], (len(idx), 1)))
        # A non-eligible inner hour remains a valid label for an earlier origin.
        self.assertEqual(y[0, 1], z[1] - d[0])
        z[-1] += 9.
        _, yy = training_paths(t, ok, t + 4 < n, d, z, n)
        self.assertEqual(yy[-1, -1], 13.)
        np.testing.assert_array_equal(y[:-1], yy[:-1])
        for wrong in (t + 1, t[::-1], np.where(t == 62, 63, t)):
            with self.assertRaises(ValueError):
                training_paths(wrong, ok, t + 4 < n, d, z, n)
        z[3] = np.nan
        with self.assertRaises(ValueError):
            training_paths(t, ok, t + 4 < n, d, z, n)

    def test_multivariate_ridge_and_unpenalized_intercept(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(4101, 6))
        x[:, 2] = 4.
        x[:, -1] = x[:, 0]
        y = 7. + rng.normal(size=(len(x), 4))
        with threadpool_limits(limits=1):
            model = fit(x, y)
            design = np.column_stack((np.ones(len(x)), x))
            penalty = np.eye(design.shape[1]) * np.sqrt(len(x) * ALPHA)
            penalty[0, 0] = 0.
            ref = np.linalg.lstsq(np.vstack((design, penalty)),
                                  np.vstack((y, np.zeros((len(penalty), 4)))), rcond=None)[0]
            np.testing.assert_allclose(np.vstack((model.intercept, model.coef)), ref,
                                       atol=1e-10, rtol=0.)
            np.testing.assert_allclose(model.residual.mean(0), 0., atol=1e-10)
            np.testing.assert_allclose(model.residual, y - design @ ref, atol=1e-10)
            np.testing.assert_allclose(fit(x, np.full_like(y, 4.)).intercept, 4.)

    def test_online_isolation(self):
        self.assertEqual(list(inspect.signature(Fit.absolute_mean).parameters), ["self", "x", "d"])
        self.assertEqual(list(inspect.signature(EmpiricalPaths.forecast).parameters),
                         ["self", "means", "batch"])
        rng = np.random.default_rng(97)
        with threadpool_limits(limits=1):
            fitted = fit(rng.normal(size=(100, 8)), rng.normal(size=(100, 4)))
            x, d = rng.normal(size=(23, 8)), rng.normal(-50., 2., 23)
            paths = EmpiricalPaths(fitted.residual)
            before = paths.forecast(fitted.absolute_mean(x, d))
            x[7:], d[7:] = 1., 20.
            after = paths.forecast(fitted.absolute_mean(x, d))
            np.testing.assert_array_equal(before.pattern_counts[:7], after.pattern_counts[:7])

    def test_same_width_and_masked_noise(self):
        x = np.tile(np.arange(1., 50.) / 10., (160, 1))
        w = [*range(25), *range(35, 39)]
        s = [*range(25, 35), *range(39, 43)]
        t = np.arange(61, 221)
        valid = np.ones((len(t), 14), dtype=bool)
        valid[:, 1] = False
        valid[::5, 3] = False
        raw = pseudo_raw(1, t, valid)
        np.testing.assert_equal(raw[:60], pseudo_raw(1, t[:60], valid[:60]))
        np.testing.assert_array_equal(np.isnan(raw), ~valid)
        params = fit_pseudo(raw[:100])
        noise = transform_pseudo(raw, params)
        self.assertTrue(np.all(noise[:, 1] == 0.))
        for v in ("S", "W", "M", "N42"):
            out = view_x(x, v, noise if v == "N42" else None)
            np.testing.assert_array_equal(out[:, w], x[:, w])
            np.testing.assert_array_equal(out[:, s], noise if v == "N42" else x[:, s] if v == "S" else 0.)
            np.testing.assert_array_equal(out[:, 43:], 0. if v == "W" else x[:, 43:])

    def test_reject_invalid_inputs(self):
        for bad in (np.zeros((0, 4)), np.ones((2, 5)), np.full((3, 4), np.nan)):
            with self.assertRaises(ValueError):
                EmpiricalPaths(bad)
        for bad in (np.zeros((2, 16), dtype=int), -np.ones((2, 16), dtype=int),
                    np.ones((2, 15), dtype=int), np.arange(32).reshape(2, 16)):
            with self.assertRaises(ValueError):
                probabilities(bad)
        for bad in ([.3] * 5, [0., 0., 0., -1., 2.], [0., 0., 0., 1., np.nan]):
            with self.assertRaises(ValueError):
                audit(np.array([bad]))
        with self.assertRaises(ValueError):
            fit(np.zeros((5, 2)), np.full((5, 4), np.inf))


if __name__ == "__main__":
    unittest.main()
