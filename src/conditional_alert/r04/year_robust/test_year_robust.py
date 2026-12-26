"""Deterministic, data-free checks of the annual objective and its solver."""
import unittest
import numpy as np

from . import (M, S, W, SETTINGS, aggregate, balanced_weights, fit, fit_pseudo,
               make_year, objective, predict, pseudo_raw, ranking, targets,
               tie_audit, transform_pseudo, view_x)


def example():
    rng = np.random.default_rng(815)
    out = []
    for i, size in enumerate((1031, 176, 199)):
        x = rng.normal(size=(size, 5))
        ids = np.full(size, -1, dtype=int)
        ids[::27] = np.arange(len(ids[::27]))
        ids[1::54] = ids[:size-1:54]
        x[ids >= 0, 0] += 1.5-i
        out.append(make_year(2000+i, x, ids))
    return out


class TestRisk(unittest.TestCase):
    def test_equal_events_and_classes(self):
        t = np.array([3, 4, 5, 6, 8, 29, 30, 32])
        ids = targets(t, np.array([6, 31]))
        np.testing.assert_array_equal(ids, [-1, 6, 6, -1, -1, 31, 31, -1])
        ids = np.delete(ids, 6)
        weights = balanced_weights(ids)
        np.testing.assert_allclose(weights, [0.125, 0.125, 0.125, 0.125, 0.125, 0.25, 0.125])
        self.assertAlmostEqual(weights[ids == 6].sum(), weights[ids == 31].sum())
        self.assertAlmostEqual(weights[ids < 0].sum(), 0.5)

    def test_missing_and_single_class_rejected(self):
        for ids in ((-1,-1), (7,7), ()):
            with self.assertRaisesRegex(ValueError, "single_class_year"):
                make_year(2000, np.zeros((len(ids), 3)), np.array(ids, dtype=int))
        with self.assertRaisesRegex(ValueError, "missing_year"):
            fit(example()[::2], "robust")
        with self.assertRaisesRegex(ValueError, "missing_year"):
            fit([], "mean")
        with self.assertRaisesRegex(ValueError, "two lead"):
            balanced_weights(np.array([1,1,1,-1]))

    def test_constant_years_and_intercept(self):
        years = [make_year(2000+i, np.zeros((i+4, 3)),
                           np.array([7, 7] + [-1]*(i+2))) for i in range(4)]
        for mode in ("mean", "robust"):
            b, info = fit(years, mode)
            np.testing.assert_array_equal(b, np.zeros(4))
            self.assertAlmostEqual(info["objective"], np.log(2.0))
            np.testing.assert_allclose(info["year_weights"], 0.25, atol=1e-14)
            trial = np.array([2., 0., 0., 0.])
            expected = 0.5*(np.logaddexp(0.,2.) + np.logaddexp(0.,-2.))
            self.assertAlmostEqual(objective(years, trial, mode, False), expected)
        for value in (0., 0.17, 100000.):
            a, w = aggregate([value]*3, "robust")
            self.assertEqual(value, a)
            np.testing.assert_allclose(w, np.full(3, 1/3))

    def test_softmax_shift_and_annual_derivative(self):
        v = np.array([0.1, 0.7, 1.6])
        val, w = aggregate(v, "robust")
        exp = np.exp(4*v)
        np.testing.assert_allclose(w, exp / exp.sum(), atol=1e-14)
        self.assertAlmostEqual(val, np.log(exp.mean())/4)
        shifted, shifted_w = aggregate(v+5000., "robust")
        self.assertAlmostEqual(shifted-5000., val, places=11)
        np.testing.assert_allclose(shifted_w, w, atol=1e-12)
        self.assertGreater(val, v.mean())
        for j in range(len(v)):
            h = np.eye(3)[j]*1e-5
            fd = (aggregate(v+h, "robust")[0]-aggregate(v-h, "robust")[0])/2e-5
            self.assertAlmostEqual(fd, w[j], places=8)
        self.assertEqual(aggregate([1.e5, 0.], "robust")[1][0], 1.)

    def test_full_gradient_hessian_and_penalty(self):
        years = example()
        b = np.linspace(-0.2, 0.15, 6)
        for mode in ("mean", "robust"):
            val, g, hess, losses, weights = objective(years, b, mode)
            expected = aggregate(losses, mode)[0] + 0.5*SETTINGS["ridge"]*(b[1:] @ b[1:])
            self.assertAlmostEqual(val, expected)
            self.assertAlmostEqual(weights.sum(), 1.)
            self.assertGreater(np.linalg.eigvalsh(hess).min(), 0.)
            for j in range(len(b)):
                db = np.eye(len(b))[j]*1e-5
                vp,gp,*_ = objective(years, b+db, mode)
                vm,gm,*_ = objective(years, b-db, mode)
                self.assertAlmostEqual((vp-vm)/2e-5, g[j], places=8)
                np.testing.assert_allclose((gp-gm)/2e-5, hess[:,j], atol=2e-9, rtol=0.)

    def test_solve_and_recompute_years(self):
        years = example()
        for mode in ("robust", "mean"):
            b, info = fit(years, mode)
            self.assertLessEqual(info["max_abs_gradient"], SETTINGS["gradient_tolerance"])
            annual = []
            for block in years:
                z = block.x @ b[1:] + b[0]
                losses = np.logaddexp(0., np.where(block.ids >= 0, -z, z))
                positive_keys = np.unique(block.ids[block.ids >= 0])
                events = [np.mean(losses[block.ids == k]) for k in positive_keys]
                annual.append(0.5*(np.mean(events)+np.mean(losses[block.ids < 0])))
            np.testing.assert_allclose(info["year_losses"], annual, atol=5e-14, rtol=0.)
            p = np.exp(4*np.array(annual)) if mode == "robust" else np.ones(3)
            np.testing.assert_allclose(info["year_weights"], p / p.sum(), atol=1e-14, rtol=0.)
            x = years[0].x
            np.testing.assert_array_equal(predict(x[:257], b)[1], predict(x, b)[1][:257])

    def test_rank_mapping_ties_and_saturation(self):
        z = np.array([-1000., -1., 0., 0., 1., 1000.])
        s = ranking(z)
        self.assertTrue(((0 < s) & (s < 1)).all())
        self.assertTrue((np.diff(s) >= 0).all())
        self.assertEqual(tie_audit(z, s)["equal_score_excess"], 1)
        tiny = np.array([0., 1.e-30])
        self.assertEqual(tie_audit(tiny, ranking(tiny))["collapsed"], 1)
        with self.assertRaisesRegex(ValueError, "saturation"):
            ranking(np.array([1e100]))

    def test_fixed_width_views_and_training_only_noise(self):
        x = np.ones((100, 49))
        t = np.arange(61, 161)
        mask = np.ones((len(t), 14), dtype=bool)
        mask[:80, 2] = False
        mask[::5, 0] = False
        raw = pseudo_raw(2000, t, mask)
        np.testing.assert_array_equal(raw[:50], pseudo_raw(2000, t[:50], mask[:50]))
        np.testing.assert_array_equal(raw[::3], pseudo_raw(2000, t[::3], mask[::3]))
        self.assertFalse(np.array_equal(raw[:, 3], pseudo_raw(2001, t, mask)[:, 3]))
        params = fit_pseudo(raw[:80])
        z = transform_pseudo(raw, params)
        self.assertTrue((z[:, 2] == 0).all())
        self.assertEqual(np.unique(z[~mask[:, 0], 0]).size, 1)
        for name, slots in (("S", range(49)), ("W", W), ("M", W+M)):
            data = view_x(x, name)
            np.testing.assert_array_equal(data[:, slots], x[:, slots])
            self.assertTrue((data[:, sorted(set(range(49))-set(slots))] == 0).all())
        n = view_x(x, "N42", z)
        np.testing.assert_array_equal(n[:, S], z)
        np.testing.assert_array_equal(n[:, W+M], x[:, W+M])
