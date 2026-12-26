"""Synthetic tests for the forward window, negative tail and paired replay."""

from dataclasses import replace
import unittest

import numpy as np

from conditional_alert.r04.cooldown.core import ranking
from conditional_alert.r04.cooldown.replay import raw_keys, replay, select
from conditional_alert.r04.joint_path import early, probabilities
from .core import (
    ARMS, ORDER, SETTINGS, FitFailure, MassClock, check_mass, fit, forward_sample,
    negative_loss, objective, predict, prepare,
)

EVENTS = tuple(range(80, 440, 30))


def toy(year=2013, split="forward", gaps=(79, 109, 110)):
    rng = np.random.default_rng(year)
    t = np.arange(61, 501)
    mass = rng.dirichlet([0.3, 0.6, 0.9, 0.4, 8.0], size=len(t))
    return MassClock(year, year - (2 if split == "evaluation" else 1), split,
                     ~np.isin(t, gaps), mass)


def sample(year=2013):
    return forward_sample(toy(year), EVENTS)


def evidence():
    data = prepare(2016, [sample(), sample(2014)])
    b = np.array([0.25, -0.07, 0.3, 0.35, -0.16])
    eps = 1e-5
    output = dict(step=eps, errors={})
    for arm in ARMS[:2]:
        _, grad, hess, _ = objective(b, data, arm)
        dg, dh = [], []
        for v in eps * np.eye(len(b)):
            left = objective(b - v, data, arm)
            right = objective(b + v, data, arm)
            dg.append((right[0] - left[0]) / (2 * eps))
            dh.append((right[1] - left[1]) / (2 * eps))
        output["errors"][arm] = dict(gradient=float(np.max(np.abs(grad - dg))),
                                      curvature=float(np.max(np.abs(hess - np.array(dh).T))))
    return output


class NegativeTail(unittest.TestCase):
    def test_constant_logits(self):
        for c in (-1e4, -10.0, 0.0, 7.0, 1e4):
            value, w = negative_loss(np.full(20, c), "tail")
            self.assertEqual(value, np.logaddexp(0.0, c))
            np.testing.assert_array_equal(w, np.full(20, 0.05))

    def test_extreme_logits_have_finite_weights(self):
        z = np.array([-1e6, -1000.0, 1.0, 1e6])
        val, w = negative_loss(z, "tail")
        self.assertAlmostEqual(val, 1e6 - np.log(4.0) / 2)
        np.testing.assert_array_equal(w, [0.0, 0.0, 0.0, 1.0])
        for bad in ([np.nan], [np.inf], []):
            with self.assertRaises(ValueError):
                negative_loss(bad, "tail")

    def test_direct_formula_and_duplication(self):
        z = np.array([-2.0, 0.4, 0.9, -1.0])
        v, w = negative_loss(z, "tail")
        raw = (1 + np.exp(z)) ** 2
        np.testing.assert_allclose(w, raw / raw.sum(), rtol=1e-14)
        self.assertAlmostEqual(v, np.log(raw.mean()) / 2)
        self.assertAlmostEqual(v, negative_loss(np.tile(z, 3), "tail")[0])
        self.assertGreater(v, negative_loss(z, "average")[0])
        self.assertLess(1 / (w @ w), len(z))

    def test_finite_differences(self):
        for row in evidence()["errors"].values():
            self.assertLess(max(row.values()), 1e-8)

    def test_equal_initial_class_weight_and_loss(self):
        data = prepare(2015, [sample()])
        self.assertAlmostEqual(data.pos_weights.sum(), 1)
        for arm in ARMS[:2]:
            f, _, _, stats = objective(np.zeros(5), data, arm)
            self.assertAlmostEqual(f, np.log(2.0))
            self.assertAlmostEqual(stats["neg_ess"], len(data.negative))

    def test_underflow_and_saturation(self):
        output = ranking(np.array([-1e6, -10.0, 0.0, 10.0, 1e6]))
        self.assertTrue(((output > 0) & (output < 1)).all())
        self.assertTrue((np.diff(output) > 0).all())
        with self.assertRaises(ValueError):
            ranking(np.array([1e300]))


class CutoffAndMass(unittest.TestCase):
    def test_event_weight_and_boundary(self):
        s = forward_sample(toy(gaps=[79]), [80, 110, 502])
        self.assertEqual(s.support["trainable"], 437)
        self.assertEqual(s.support["distinct_early"], 2)
        np.testing.assert_array_equal(s.event_weight[s.event_weight > 0], [1.0, 0.5, 0.5])
        with self.assertRaises(FitFailure):
            prepare(2015, [s])

    def test_forward_cutoff_and_split(self):
        with self.assertRaises(ValueError):
            replace(toy(), fit_through=2013)
        with self.assertRaises(ValueError):
            forward_sample(toy(2014, "validation"), EVENTS)
        for seq in ([], [sample(2014)], [sample(), sample(2014)], [sample(), sample()]):
            with self.assertRaises(ValueError):
                prepare(2015, seq)
        with self.assertRaises(FitFailure):
            prepare(2015, [forward_sample(toy(), [])])

    def test_wrong_order_sum_and_probability(self):
        x = toy()
        with self.assertRaises(ValueError):
            replace(x, order=ORDER[::-1])
        for v in (np.nan, 2.0, -0.1):
            m = x.mass.copy()
            m[0, 0] = v
            with self.assertRaises(ValueError):
                replace(x, mass=m)
        counts = np.arange(16, dtype=np.int64)[None, :]
        mass, _, _ = probabilities(counts)
        check_mass(mass, counts, early(mass))
        with self.assertRaises(ValueError):
            check_mass(mass[:, [1, 0, 2, 3, 4]], counts, early(mass))
        with self.assertRaises(ValueError):
            check_mass(mass, counts, np.zeros(1))

    def test_training_rank_is_fixed(self):
        s = sample()
        with self.assertRaises(FitFailure):
            prepare(2015, [replace(s, x=np.ones_like(s.x))])

    def test_common_transform_and_causal_prefix(self):
        data = prepare(2015, [sample()])
        a = toy(2015, "evaluation")
        b = replace(a, mass=a.mass.copy())
        b.mass[300:] = np.roll(b.mass[300:], 1, axis=1)
        for arm in ARMS[:2]:
            model, trace = fit(data, arm)
            self.assertLessEqual(model["gradient_inf"], SETTINGS["gradient_tol"])
            self.assertEqual(model["transform"], data.transform)
            self.assertLessEqual(model["curvature_df"], 5.0)
            self.assertTrue(all(i["loss"] >= j["loss"] for i,j in zip(trace,trace[1:])))
            x, _ = predict(model, a)
            y, _ = predict(model, b)
            np.testing.assert_array_equal(x[:300], y[:300])
            self.assertTrue((x[300:] != y[300:]).any())
            with self.assertRaises(ValueError):
                predict(model, toy(2016, "evaluation"))

    def test_unfiltered_end_and_budget_ties(self):
        c = toy(2014, "validation", gaps=())
        best, _, _ = select(c, EVENTS, np.ones(440))
        self.assertTrue(np.isinf(best["c"]))
        f = toy(2015, "evaluation", gaps=())
        raw = raw_keys(f, np.ones(440), 0.5)
        self.assertEqual(raw[-1], 500)
        self.assertEqual(replay(f, [502], (raw[-1],), "cool3")["stats"]["two"], 1)
