from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from conditional_alert.tests.examples import synthetic
from conditional_alert.fit import (NAMES, _minimize, direct_weights, fit_components, fit_direct,
                    fit_hazard, fit_student, hazard_rows, logistic_loss,
                    softmax_loss, standardized, student_loss)
from conditional_alert.inputs import LX, S, W, Invalid, masked


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, *_ = synthetic()
        cls.x = cls.data.v.x

    def test_derivatives(self):
        rng = np.random.default_rng(42)
        rows = np.arange(53)
        x, L = self.x[rows], self.data.v.L[rows]
        y = (self.data.Z[rows] - self.data.v.D[rows]) / 10
        h, target, *_ = hazard_rows(self.data.take(rows), x)
        d = np.column_stack((np.ones(len(x)), x))
        classes = rng.integers(6, size=len(x))
        weights = rng.uniform(.2, 1.8, size=len(h))
        for dim, fn in [
            (54, lambda p: student_loss(p, x, L, y)),
            (21, lambda p: logistic_loss(p, h, target, weights, 10.)),
            (300, lambda p: softmax_loss(p, d, classes)),
        ]:
            p = rng.normal(0., .1, size=dim)
            _, grad = fn(p)
            hstep = 1e-5
            for direction in np.eye(dim):
                delta = hstep * direction
                num = (fn(p + delta)[0] - fn(p - delta)[0]) / (2 * hstep)
                self.assertAlmostEqual(num, float(grad @ direction), delta=2e-7)

    def test_risk_clock_and_scale(self):
        data = self.data
        design, target, horizon, center, sd = hazard_rows(data, self.x)
        idx = np.flatnonzero(data.Z > -50)
        zd = np.stack((data.Z[idx], data.Z[idx] - data.v.D[idx]), axis=1)
        np.testing.assert_array_equal(center, zd.mean(0))
        np.testing.assert_array_equal(sd, zd.std(0))
        rep = np.repeat(idx, np.minimum(data.lead[idx] + 1, 5))
        np.testing.assert_array_equal(design[:, 5:17], self.x[rep][:, LX])
        np.testing.assert_array_equal(design[:, 1:5], horizon[:, None] == np.arange(1, 5))
        np.testing.assert_allclose(design[:, 19:21], design[:, 17:19]*(horizon[:, None]-2)/2)
        np.testing.assert_array_equal(target, data.lead[rep] == horizon)
        self.assertTrue((horizon <= data.lead[rep]).all())
        self.assertTrue((data.Z[rep] > -50).all())
        self.assertEqual(len(design), 3575)
        np.testing.assert_array_equal(standardized(np.array([1., 1.]), 0., np.array([0., 1e-9])), [0., 0.])

    def test_student_support(self):
        data = self.data
        self.assertEqual(fit_student(data.take(slice(499)), self.x[:499])["status"], "insufficient_fit")
        self.assertEqual(fit_student(data.take(slice(500)), self.x[:500])["status"], "ok")
        ok = data.take(data.Z > -50)
        self.assertTrue(fit_student(ok, ok.v.x)["support"]["tail_unsupported"])
        flat = replace(ok, Z=ok.v.D)
        self.assertEqual(fit_student(flat, flat.v.x)["status"], "insufficient_fit")
        with self.assertRaises(Invalid):
            replace(data, Z=np.where(data.Z <= -50, -49.99, data.Z))

    def test_hazard_support_and_distinct_events(self):
        d = self.data
        for select in [d.Z <= -50, d.lead == 99, d.lead == 0, d.t < 300]:
            sub = d.take(select)
            self.assertEqual(fit_hazard(sub, sub.v.x)["status"], "insufficient_events")
        few = d.take(d.t < 400)
        risk = fit_hazard(few, few.v.x)
        self.assertEqual(risk["status"], "ok")
        self.assertEqual(risk["support"]["events"], 5)
        self.assertTrue(risk["support"]["sparse"])
        no_two = d.take(d.lead != 2)
        risk = fit_hazard(no_two, no_two.v.x)
        self.assertEqual(risk["support"]["unsupported"], [2])
        self.assertEqual(risk["status"], "ok")

    def test_missing_direct_categories_do_not_cancel_main(self):
        d = self.data
        for absent in [(-1,), (0,), (1,), (2,), (3, 4), (99,)]:
            sub = d.take(~np.isin(d.lead, absent))
            self.assertEqual(fit_direct(sub, sub.v.x, "six")["status"], "insufficient_events")
        sub = d.take((d.lead != 0) | (d.t < 300))
        comp = fit_components(sub, "S")
        self.assertEqual(comp["six"]["status"], "insufficient_events")
        for key in ("student", "hazard", "binary", "weighted"):
            self.assertEqual(comp[key]["status"], "ok")
        for key in ("binary", "weighted"):
            for select in [d.lead == 99, d.lead == 1, d.t < 300]:
                sub = d.take(select)
                self.assertEqual(fit_direct(sub, sub.v.x, key)["status"], "insufficient_events")
        w = direct_weights(np.array([-1, 0, 1, 2, 3, 4, 99]), "weighted")
        np.testing.assert_allclose(w / w[0], [1., 6., 12., 12., 1., 1., 1.])
        self.assertAlmostEqual(w.mean(), 1.)

    def test_inactive_slopes_zero(self):
        for view in ("M", "W"):
            comp = fit_components(self.data, view)
            closed = np.flatnonzero((masked(self.x, view) == 0).all(0))
            self.assertEqual(len(closed), 14 if view == "M" else 20)
            for name in ("student", *NAMES):
                p = np.array(comp[name]["params"])[:300 if name == "six" else 50].reshape(-1, 50)
                self.assertFalse(p[:, 1 + closed].any())
            self.assertFalse(any(comp["hazard"]["params"][13 if view == "M" else 10:17]))

    def test_retry_only_once_and_from_last_finite_point(self):
        seen = []

        def fake(fn, initial, **kw):
            self.assertEqual(kw["options"]["maxiter"], 1000)
            seen.append(initial.copy())
            return SimpleNamespace(x=initial + 1., fun=2., jac=np.ones(1), nit=1000, nfev=1001,
                                   success=False, message="limit")
        with patch("conditional_alert.fit.minimize", fake):
            result = _minimize("example", lambda x: (2., np.ones(1)), [0.], 2, {}, summed=True)
        self.assertEqual(result["status"], "invalid")
        self.assertEqual(len(result["attempts"]), 2)
        np.testing.assert_array_equal(seen, [[0.], [1.]])
        result = _minimize("example", lambda x: (np.nan, np.zeros(1)), [0.], 2, {}, summed=True)
        self.assertEqual(result["status"], "invalid")
        self.assertIsNone(result["params"])
