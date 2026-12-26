"""Deterministic examples on small artificial hourly calendars."""

from dataclasses import replace
from math import inf
import unittest

import numpy as np

from .config import START
from .net import Online, fit, gates, labels, predict
from .replay import damage, replay


def clock(year=2013, split="forward", hot=(), *, last=500, gaps=(), constant=False):
    """Keep every hour on the clock, even when it cannot issue an alert."""
    t = np.arange(START, last + 1)
    r = np.full(t.shape, 0.03) if constant else 0.03 + (t % 5) * 0.01
    e = np.where(np.isin(t, hot), 0.60 if constant else 0.55 + (t % 7) * 0.03, 0.0)
    cutoff = year - (2 if split == "evaluation" else 1)
    return Online(year, cutoff, split, ~np.isin(t, gaps), r, e, e + 0.01)


def sample(year=2013):
    return labels(clock(year, hot=np.arange(78, 438, 30)), np.arange(80, 260, 30))


def constant_features_model(*, neutral=False):
    """Fit on 13 identical feature rows with two different reward mixtures."""
    times = np.arange(78, 468, 30)
    events = times[:6] + 2
    if neutral:
        # Four same-hour hits, two early hits and seven false alerts sum to zero.
        events[:4] -= 2
    return fit(2015, [labels(clock(hot=times, constant=True), events)])


class ForwardTargets(unittest.TestCase):
    def test_change_needs_two_eligible_hours(self):
        f = clock(hot=[61, 63, 64], gaps=[62])
        x = f.features()
        self.assertEqual(x.shape, (440, 7))
        self.assertTrue((x[:3, 4:] == 0).all())
        np.testing.assert_array_equal(x[3, 4:], x[3, [0, 1, 3]] - x[2, [0, 1, 3]])

    def test_branch_does_not_change_the_reference_trajectory(self):
        q = labels(clock(hot=[61, 62, 63, 64]), [64])
        self.assertEqual(q["offline"][:, 0].tolist(), [61, 64])
        self.assertEqual(q["offline"][0].tolist(), [61, 62, -1, 64, -0.5, 1.25, -1.75])
        self.assertEqual(q["stat"]["false_blocks_early"], 1)
        self.assertEqual(q["stat"]["cooling_excluded"], 2)

    def test_wait_takes_first_opportunity_even_if_second_is_better(self):
        q = labels(clock(hot=[61, 62, 63]), [65])
        self.assertEqual(q["offline"][0, 1], 62)
        self.assertEqual(q["y"][0], 0.0)
        q = labels(clock(hot=[61, 62, 63], gaps=[62]), [65])
        self.assertEqual(q["offline"][0, 1], 63)
        self.assertEqual(q["y"][0], -1.75)

    def test_complete_followup_at_calendar_end(self):
        q = labels(clock(hot=[67, 69], last=69), [71])
        self.assertEqual(q["offline"].tolist(), [[67, 69, -1, 71, -0.5, 1.25, -1.75]])
        short = labels(clock(hot=[68], last=69), [])
        self.assertEqual(short["stat"]["incomplete_excluded"], 1)
        self.assertEqual(short["stat"]["rows"], 0)

    def test_no_later_trigger_and_all_lead_bins(self):
        for event, expected in ((79, -0.5), (80, 0.25), (81, 1.25), (82, 1.25), (83, -0.5)):
            with self.subTest(event=event):
                q = labels(clock(hot=[80]), [event])
                self.assertEqual(q["stat"]["no_trigger"], 1)
                self.assertEqual(q["y"][0], expected)


class ForwardModel(unittest.TestCase):
    def test_order_cutoff_and_split(self):
        for sequence in ([], [sample(2014)], [sample(), sample()], [sample(), sample(2014)]):
            with self.assertRaises(ValueError):
                fit(2015, sequence)
        model = fit(2016, [sample(), sample(2014)])
        self.assertEqual(model["support"]["distinct_now_hits"], 12)
        with self.assertRaises(ValueError):
            labels(clock(2014, "validation"), [])
        with self.assertRaises(ValueError):
            replace(clock(), fit=2013)
        with self.assertRaises(ValueError):
            predict(model, clock(2015, "evaluation"))
        with self.assertRaises(ValueError):
            predict(model, clock(2015, "forward"))

    def test_insufficient_or_constant_target(self):
        times = np.arange(78, 438, 30)
        equal_returns = labels(clock(hot=np.r_[times, times + 1]), times[:6] + 2)
        for block in (labels(clock(), []), equal_returns):
            with self.assertRaisesRegex(ValueError, "insufficient_support"):
                fit(2015, [block])

    def test_invalid_probability_or_nonfinite_target(self):
        f = clock()
        with self.assertRaises(ValueError):
            replace(f, R=np.full_like(f.R, 0.999))
        q = sample()
        q["y"][0] = np.nan
        with self.assertRaises(ValueError):
            fit(2015, [q])

    def test_against_augmented_least_squares(self):
        q = sample()
        model = fit(2015, [q])
        x = q["x"]
        sd = x.std(axis=0)
        z = (x - x.mean(axis=0)) / np.where(sd < 1e-8, 1.0, sd)
        z[:, sd < 1e-8] = 0.0
        matrix = np.vstack([
            np.column_stack([np.ones(len(z)), z]),
            np.column_stack([np.zeros(7), np.sqrt(10.0) * np.eye(7)]),
        ])
        beta = np.linalg.lstsq(matrix, np.r_[q["y"], np.zeros(7)], rcond=None)[0]
        np.testing.assert_allclose(model["beta"], beta, atol=1e-12, rtol=1e-12)


class OnlineActions(unittest.TestCase):
    def test_future_changes_do_not_affect_prefix(self):
        f = clock(2015, "evaluation", [61, 78, 100])
        g = clock(2015, "evaluation", [61, 78, 101, 110], gaps=[79, 90])
        model = fit(2015, [sample()])
        a, v, ab, _ = gates(f, model, 0.5, np.isin(f.t, [65, 100]))
        b, w, bb, _ = gates(g, model, 0.5, np.isin(g.t, [65, 104]))
        keep = f.t <= 78
        np.testing.assert_array_equal(v[keep], w[keep])
        np.testing.assert_array_equal(ab[keep], bb[keep])
        for key in a:
            np.testing.assert_array_equal(a[key][keep], b[key][keep])
        self.assertFalse(np.array_equal(f.features()[~keep], g.features()[~keep]))

    def test_threshold_inclusive_but_gain_strict(self):
        f = clock(2015, "evaluation", [61, 62, 63], gaps=[63], constant=True)
        j = np.isin(f.t, [62, 88])
        model = constant_features_model(neutral=True)
        a, gain, _, opportunity = gates(f, model, 0.60, j)
        self.assertEqual(f.t[opportunity].tolist(), [61])
        self.assertEqual(gain[0], 0.0)
        self.assertEqual(f.t[a["fixed"]].tolist(), [61, 62, 88])
        np.testing.assert_array_equal(a["net"], j)
        for act in gates(f, constant_features_model(), inf, j)[0].values():
            np.testing.assert_array_equal(act, j)
        with self.assertRaises(ValueError):
            gates(f, model, 0.6, ~f.valid)

    def test_cooldown_can_suppress_baseline_with_or_without_recovery(self):
        # The extra alert at 61 misses event 65 and suppresses J at 63.
        # An additional trigger at 64 can recover the event after cooldown.
        model = constant_features_model()
        for hot, lost in (([61, 63], True), ([61, 63, 64], False)):
            with self.subTest(hot=hot):
                f = clock(2015, "evaluation", hot)
                j = np.isin(f.t, [63])
                gate = np.isin(f.t, [61])
                actions, _, _, _ = gates(f, model, 0.5, j)
                self.assertTrue(all(np.all(mask[j]) for mask in actions.values()))
                base = replay(f, [65], gate, j)
                trial = replay(f, [65], gate, actions["net"])
                self.assertEqual(base["hit"], {65: 63})
                self.assertEqual(trial["issues"], {61} if lost else {61, 64})
                self.assertEqual(trial["fa"], {61})
                blocked, = damage(base, trial)
                self.assertTrue(blocked["prior_add"] and blocked["prior_false"])
                self.assertEqual(blocked["lost_hit"], lost)
                self.assertEqual(blocked["lost_early"], lost)

    def test_chain_gap_and_single_match(self):
        f = clock(2015, "evaluation")
        raw = np.isin(f.t, [61, 85, 109, 134])
        gate = np.zeros_like(raw)
        with self.assertRaisesRegex(ValueError, "annual event keys"):
            replay(f, [87, 111], gate, raw, "merge24_same_raw")
        trial = replay(f, [86, 111], gate, raw, "merge24_same_raw")
        self.assertEqual(trial["issues"], {61, 134})
        self.assertEqual(trial["hit"], {86: 85})
        self.assertEqual(trial["fa"], {134})
