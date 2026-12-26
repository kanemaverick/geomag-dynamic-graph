from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.special import stdtr

from conditional_alert.tests.examples import synthetic
from conditional_alert.audit import crps_t, quadrature_audit, select_threshold, z_metrics
from conditional_alert.fit import fit_components
from conditional_alert.inputs import ARMS, LX, S, Invalid, Visible
from conditional_alert.predict import (MASS, _conditional, _integrate, check_probability, predict,
                        predict_direct)


class PredictTests(TestCase):
    @classmethod
    def setUpClass(cls):
        d, v, t, ok, _, Z, lead, _ = synthetic()
        cls.v, cls.t, cls.ok, cls.Z, cls.lead = v, t, ok, Z, lead
        cls.comp = {k: fit_components(d, k) for k in ("W", "M", "S")}
        cls.s = cls.comp["S"]
        cls.main = predict(cls.s, cls.s, v)

    def test_arm_reuse(self):
        parts = {}
        for arm, (a, b) in ARMS.items():
            parts[arm] = predict(self.comp[a], self.comp[b], self.v.take(slice(28)))
            p = parts[arm]
            self.assertLess(check_probability(np.array([p[k] for k in MASS]).T), 1e-10)
            np.testing.assert_array_equal(p["E"], p["p1"] + p["p2"])
            np.testing.assert_array_equal(p["H"], p["p0"] + p["E"])
            np.testing.assert_array_equal(p["F"], p["p3"] + p["p4"])
        for x, y in (("00", "01"), ("10", "11")):
            np.testing.assert_array_equal(parts[x]["R"], parts[y]["R"])
        self.assertTrue(np.any(parts["10"]["E"] != parts["11"]["E"]))

    def test_conditional_median_and_references(self):
        p = predict(self.s, self.s, self.v, points=1)
        np.testing.assert_array_equal(self.main["R"], p["R"])
        self.assertTrue(np.any(p["E"] != self.main["E"]))
        six = predict_direct(self.s, self.v, "six")
        np.testing.assert_allclose(six["E"], six["p1"] + six["p2"])
        np.testing.assert_allclose(six["H"], six["p0"] + six["E"])
        for key in ("binary", "weighted"):
            self.assertEqual(list(predict_direct(self.s, self.v, key)), ["H"])

    def test_analytic_first_event_and_zero_lead(self):
        s = deepcopy(self.s)
        s["hazard"]["params"] = [0.] * 21
        z = _integrate(np.array([-50.]), np.ones(1), np.zeros((1, 12)), np.zeros(1), s, 32)
        # R=1/2, each conditional h=1/2. p0 counts toward H only.
        np.testing.assert_allclose(z[0], [.5, .25, .125, .0625, .03125, .015625, .015625])
        i = np.flatnonzero(self.Z == -50.)
        self.assertTrue((self.lead[i] == -1).all())
        self.assertTrue((self.lead[i-1] == 0).all())
        self.assertTrue((self.lead[i-2] == 1).all())
        self.assertTrue((self.lead[i-3] == 2).all())
        self.assertTrue((self.lead[i-4] == 3).all())
        # The held-out truth never overwrites the inferred R at those same keys.
        self.assertTrue((self.main["R"][i] < 1.).all())
        with self.assertRaises(Invalid):
            _conditional(np.zeros(21), np.zeros(2), np.ones(2), np.zeros((1, 12)),
                         np.zeros(1), np.array([[-50.]]))

    def test_zero_and_rare_survival(self):
        v = self.v.take(slice(1))
        with patch("conditional_alert.predict._conditional", side_effect=AssertionError("zero tail called")):
            mass = _integrate(np.array([-1.e100]), np.ones(1), v.x[:, LX], v.D, self.s, 32)
        np.testing.assert_array_equal(mass[0], [1., 0., 0., 0., 0., 0., 0.])
        rare = _integrate(np.array([-1.e6]), np.ones(1), v.x[:, LX], v.D, self.s, 32)
        self.assertGreater(rare[0, 1:].sum(), 0.)
        np.testing.assert_allclose(rare[0, 1:].sum(), stdtr(5., -999950.), rtol=1e-13, atol=0.)

    def test_legitimate_controls_and_wrong_control(self):
        v = self.v.take(slice(32))
        x = v.x.copy()
        x[:, S] = -x[:, S]
        ctrl = Visible(x, v.D, v.L)
        out = predict(self.s, self.s, v, risk_visible=ctrl)
        np.testing.assert_allclose(self.main["R"][:32], out["R"], atol=1e-12)
        x[:, 43] += .2
        with self.assertRaises(Invalid):
            predict(self.s, self.s, v, risk_visible=Visible(x, v.D, v.L))

    def test_no_truth_or_future_argument_and_prefix(self):
        for keyword in ["Z", "label", "J", "gate", "future", "lead", "eligible"]:
            with self.assertRaises(TypeError):
                predict(self.s, self.s, self.v, **{keyword: self.Z})
        x = self.v.x.copy()
        D = self.v.D.copy()
        L = self.v.L.copy()
        x[200:] = -x[200:]
        D[200:] = -200.
        L[200:] = -L[200:]
        altered = predict(self.s, self.s, Visible(x, D, L))
        for key in self.main:
            np.testing.assert_allclose(self.main[key][:200], altered[key][:200], atol=1.e-10, rtol=0.)

    def test_malformed_predictions(self):
        broken = deepcopy(self.s)
        broken["hazard"]["params"][0] = np.inf
        with self.assertRaises(Invalid):
            predict(self.s, broken, self.v)
        with self.assertRaises(Invalid):
            predict(self.s, self.s, self.v, points=16)
        for probs in [[1., -1.e-6], [-.3, 1.3], [np.nan, 0.], [1., 1.]]:
            with self.assertRaises(Invalid):
                check_probability([probs])

    def test_integral_vs_quadrature_and_action_audit(self):
        check = predict(self.s, self.s, self.v, points=64)
        val = select_threshold(self.t, self.ok, self.main["E"], self.lead)
        audit = quadrature_audit(self.t, self.ok, self.main, check, val["selected"]["c"])
        self.assertEqual(audit["max_abs"]["R"], 0.)
        self.assertGreater(audit["max_abs"]["E"], 0.)
        self.assertLess(audit["max_mass_abs"], .001)
        # Independent CRPS definition as an integral of squared CDF errors.
        for y in (-10., .35, 2.):
            a = quad(lambda z: stdtr(5., z) ** 2, -np.inf, y)[0]
            b = quad(lambda z: stdtr(5., -z) ** 2, y, np.inf)[0]
            self.assertAlmostEqual(float(crps_t(np.zeros(1), np.ones(1), np.array([y]))[0]),
                                   a+b, places=10)
        metrics = z_metrics(self.main, self.Z, self.ok)
        self.assertEqual(metrics["n"], int(self.ok.sum()))
        self.assertTrue(0. <= metrics["coverage90"] <= 1.)

    def test_threshold_tie_budget_and_cooldown(self):
        t = np.arange(61, 190)
        ok = np.full(len(t), True)
        lead = np.full(len(t), 99)
        lead[:4] = [2, 1, 0, -1]
        scores = np.zeros(len(t))
        self.assertEqual(select_threshold(t, ok, scores, lead)["reason"], "no_positive_score")
        scores[:105] = .7
        r = select_threshold(t, ok, scores, lead)
        self.assertEqual(r["selected"]["c"], "+inf")
        self.assertEqual(r["candidates"][1]["raw"], 105)
        scores[:4] = .8
        selected = select_threshold(t, ok, scores, lead)["selected"]
        self.assertEqual((selected["raw"], selected["issued"], selected["early"],
                          selected["hits"], selected["false"]), (4, 2, 1, 1, 1))
        lead[:2] = 99
        self.assertEqual(select_threshold(t, ok, scores, lead)["reason"], "no_opportunity")
