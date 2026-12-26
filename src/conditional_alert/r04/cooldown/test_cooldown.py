"""Short synthetic calendars. The enumerator uses no marginal recursion."""

import itertools
from dataclasses import replace
from math import inf
import unittest

import numpy as np

from .core import (
    ARMS, NAMES, SETTINGS, START, Clock, FitFailure, expectation, fit, forward_sample,
    objective, predict, prepare, ranking,
)
from .replay import groups, paired, raw_keys, replay, select


def clock(year=2013, split="forward", size=240, gaps=()):
    t = np.arange(START, START + size)
    phase = (t + year) % 17
    r = 0.02 + phase * 0.002
    now = 0.03 + (t % 4) * 0.02
    early = 0.02 + (t % 11) * 0.024
    scores = np.column_stack((r, now, early, early * 0.55, 0.1 - phase * 0.002))
    return Clock(year, year - (2 if split == "evaluation" else 1), split,
                 ~np.isin(t, gaps), scores)


def sample(year=2013):
    return forward_sample(clock(year, gaps=[61, 93, 94, 122, 200]), [80, 124, 201, 267])


def enumerate_draws(prob, mask):
    """Sum over independent action draws even for blocked and disabled hours."""
    a = np.zeros(len(prob))
    mass = 0.0
    for draws in itertools.product((0, 1), repeat=len(prob)):
        path = 1.0
        issued = []
        last = -3
        for t, draw in enumerate(draws):
            path *= prob[t] if draw else 1 - prob[t]
            if mask[t] and draw and t - last >= 3:
                issued.append(t)
                last = t
        mass += path
        a[issued] += path
    np.testing.assert_allclose(mass, 1.0, atol=1e-14, rtol=0.0)
    return a


def central(fun, x, step=1e-5):
    return np.array([(fun(x + h) - fun(x - h)) / (2 * step)
                     for h in np.eye(len(x)) * step])


def gradient_evidence():
    prob = np.array([0.14, 0.84, 0.32, 0.55, 0.73, 0.19])
    reward = np.array([-0.5, 1.25, 0.25, -0.5, 1.25, -0.5])
    errors = dict(marginal=0.0, expected=0.0, grad_prob=0.0)
    for bits in itertools.product((False, True), repeat=6):
        mask = np.array(bits)
        exact = enumerate_draws(prob, mask)
        ret, grad, issued = expectation(prob * mask, reward)
        diff = central(lambda p: expectation(p * mask, reward)[0], prob)
        errors["marginal"] = max(errors["marginal"], float(np.max(np.abs(issued - exact))))
        errors["expected"] = max(errors["expected"], abs(float(exact @ reward) - ret))
        errors["grad_prob"] = max(errors["grad_prob"], float(np.max(np.abs(diff - grad * mask))))
    data = prepare(2016, [sample(), sample(2014)])
    beta = np.linspace(-0.45, 0.37, len(NAMES) + 1)
    for arm in ARMS[:2]:
        grad = objective(beta, data, arm)[1]
        diff = central(lambda b: objective(b, data, arm)[0], beta)
        errors["grad_" + arm] = float(np.max(np.abs(diff - grad)))
    return dict(hours=6, masks=64, paths_per_mask=64, paths=4096, step=1e-5,
                max_abs=errors)


class MarginalTests(unittest.TestCase):
    def test_exact_and_gradient(self):
        for name, value in gradient_evidence()["max_abs"].items():
            limit = 1e-12 if name in ("expected", "marginal") else 1e-8
            self.assertLess(value, limit, name)

    def test_gap_advances_clock_even_when_ineligible(self):
        p = [1, 0, 1, 1, 1, 0, 1]
        value, _, a = expectation(p, [-0.5, 0, 1.25, 0.25, 0, 0, 1.25])
        np.testing.assert_array_equal(a, [1, 0, 0, 1, 0, 0, 1])
        self.assertEqual(value, 1.0)
        np.testing.assert_array_equal(expectation(p, np.zeros(7), False)[2], p)

    def test_lost_future_reward_changes_sign(self):
        p = [0.3, 1.0, 0.0]
        r = [0.25, 1.25, 0.0]
        self.assertEqual(expectation(p, r)[1][0], -1.0)
        self.assertEqual(expectation(p, r, False)[1][0], 0.25)
        self.assertEqual(expectation([1, 1, 1], [-0.5, 1.25, 1.25])[0], -0.5)

    def test_year_reset_and_full_followup(self):
        q = forward_sample(clock(size=9), [71])
        np.testing.assert_array_equal(q.trainable, [1] * 7 + [0, 0])
        self.assertEqual(q.reward[-1], 0.0)
        self.assertFalse(q.early.any())
        for _ in range(2):
            np.testing.assert_array_equal(expectation([1.0, 1.0], [1.0, 1.0])[2], [1, 0])
        data = prepare(2016, [sample(), sample(2014)])
        beta = np.zeros(9)
        actual = objective(beta, data, "aware")[2]["expected"]
        expected = sum(enumerated_half_path(m, r) for _, m, _, r in data.blocks) / data.hours
        self.assertAlmostEqual(actual, expected, places=14)

    def test_invalid_probability(self):
        for p in ([-0.1], [1.01], [np.nan]):
            with self.assertRaises(ValueError):
                expectation(p, [1])


def enumerated_half_path(mask, rewards):
    # Independent state distribution over the remaining blocked hours.
    free, one, two = 1.0, 0.0, 0.0
    earned = 0.0
    for ok, reward in zip(mask, rewards):
        issued = free * 0.5 if ok else 0.0
        earned += issued * reward
        free, one, two = free - issued + one, two, issued
    return earned


class TrainingTests(unittest.TestCase):
    def test_label_bins_and_distinct_events(self):
        q = forward_sample(clock(), [80, 110])
        np.testing.assert_array_equal(q.reward[77-START:82-START], [-0.5, 1.25, 1.25, 0.25, -0.5])
        self.assertEqual(q.support["positive"], 4)
        self.assertEqual(q.support["distinct_early"], 2)
        with self.assertRaises(FitFailure):
            prepare(2015, [q])

    def test_no_forward_or_validation_leak(self):
        with self.assertRaises(ValueError):
            forward_sample(clock(2014, "validation"), [80])
        with self.assertRaises(ValueError):
            replace(clock(), fit_through=2013)
        for blocks in ([], [sample(2014)], [sample(), sample(2014)], [sample(), sample()]):
            with self.assertRaises(ValueError):
                prepare(2015, blocks)
        with self.assertRaises(FitFailure):
            prepare(2015, [forward_sample(clock(), [])])

    def test_only_trainable_rows_scale_features(self):
        q = sample()
        x = q.x.copy()
        x[~q.trainable] += 1000
        a = prepare(2015, [q])
        b = prepare(2015, [replace(q, x=x)])
        self.assertEqual(a.transform, b.transform)
        self.assertEqual(a.hours, q.support["trainable"])
        beta = np.zeros(9)
        for arm in ARMS[:2]:
            self.assertEqual(objective(beta, a, arm)[0], objective(beta, b, arm)[0])
            np.testing.assert_array_equal(objective(beta, a, arm)[1], objective(beta, b, arm)[1])

    def test_shared_denominator_and_optimizer(self):
        data = prepare(2015, [sample()])
        beta = np.zeros(9)
        beta[0] = -3.0
        a, b = [objective(beta, data, arm)[2] for arm in ARMS[:2]]
        self.assertEqual(a["supervised"], b["supervised"])
        self.assertEqual(a["penalty"], b["penalty"])
        self.assertNotEqual(a["expected"], b["expected"])
        for arm in ARMS[:2]:
            model, trace = fit(data, arm)
            self.assertLessEqual(model["gradient_inf"], SETTINGS["gradient_tol"])
            self.assertEqual(model["trainable"], data.hours)
            self.assertEqual(model["transform"], data.transform)
            self.assertTrue(all(y["loss"] <= x["loss"] for x, y in zip(trace, trace[1:])))

    def test_causal_prefix_and_missing_hours(self):
        a = clock(2015, "evaluation", gaps=[63])
        b = clock(2015, "evaluation", gaps=[63, 130, 131])
        b.scores[b.t > 129, :2] *= 0.1
        self.assertTrue(np.all(a.features()[[0, 2, 3], 5:] == 0))
        data = prepare(2015, [sample()])
        for arm in ARMS[:2]:
            model, _ = fit(data, arm)
            left = predict(model, a)[0]
            right = predict(model, b)[0]
            keep = a.t <= 129
            np.testing.assert_array_equal(left[keep], right[keep])
            self.assertTrue(np.any(left[~keep] != right[~keep]))
            with self.assertRaises(ValueError):
                predict(model, clock(2016, "evaluation"))

    def test_export_mapping(self):
        x = np.array([-1000.0, -30.0, -1.0, 0.0, 1.0, 30.0, 1000.0])
        self.assertTrue((np.diff(ranking(x)) > 0).all())
        with self.assertRaises(ValueError):
            ranking(np.array([np.inf]))


class ReplayTests(unittest.TestCase):
    def test_validation_budget_and_ties(self):
        v = clock(2014, "validation", size=400)
        x = np.where(v.t < 166, 0.5, 0.0)
        self.assertEqual(select(v, [80], x)[0]["c"], inf)
        x = np.where(np.isin(v.t, [78, *range(100, 133, 3)]), 0.5, 0.0)
        self.assertEqual(select(v, [80], x)[2], "no_nonempty_feasible_cutoff")
        x[v.t == 130] = 0.0
        self.assertEqual(select(v, [80], x)[0]["c"], 0.5)
        self.assertEqual(select(v, [], x)[2], "no_early_opportunity")
        self.assertEqual(select(v, [80], 0.0 * x)[2], "no_positive_score")
        self.assertEqual(len(select(v, [80], v.t / 500.0)[1]), 105)

    def test_end_of_year_evaluation_unlimited(self):
        f = clock(2015, "evaluation")
        x = np.full(len(f.valid), 0.55)
        raw = raw_keys(f, x, 0.55)
        self.assertGreater(len(raw), 104)
        self.assertEqual(raw[-1], f.n_hours - 3)
        self.assertEqual(replay(f, [f.n_hours - 1], (raw[-1],), "cool3")["stats"]["two"], 1)
        with self.assertRaises(ValueError):
            select(f, [80], x)

    def test_blocked_unissued_and_recovered(self):
        f = clock(2015, "evaluation")
        a = replay(f, [65], (61, 63), "cool3")
        b = replay(f, [65], (61, 63, 64), "cool3")
        self.assertEqual(a["issued"], {61})
        self.assertEqual(b["issued"], {61, 64})
        self.assertEqual(paired(b, a)["gained"], 1)
        self.assertEqual(paired(a, b)["lost_hits"], 1)

    def test_same_keys_chain_and_actual_match(self):
        f = clock(2015, "evaluation")
        raw = (61, 85, 109, 134)
        a = replay(f, [86, 111], raw, "merge24_same_raw")
        self.assertEqual(groups(raw, "merge24_same_raw"), [[61, 85, 109], [134]])
        self.assertEqual(a["first"], {86: 61})
        self.assertEqual(a["matched"], {86: 85})
        self.assertEqual(a["false"], {134})
        with self.assertRaises(ValueError):
            replay(f, [86, 110], raw, "cool3")
