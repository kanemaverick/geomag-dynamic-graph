"""Cross-check two paths using synthetic first crossings and validation scores."""
from unittest import TestCase

import numpy as np

from conditional_alert import audit, metrics as m, policy


class CrossChecks(TestCase):
    def setUp(self):
        self.t = np.arange(61, 321)
        self.valid = np.ones_like(self.t, dtype=bool)

    def test_exact_issue_boundaries_and_chain_matching(self):
        t, valid = self.t, self.valid
        events = np.array([65, 92, 117, 200])
        raw = np.isin(t, [61, 63, 64, 88, 91, 116, 200])
        now = m.replay(t, valid, events, raw)
        self.assertEqual(now["matches"], {65: 64, 92: 91, 117: 116, 200: 200})
        self.assertEqual(now["early_ids"], {65, 92, 117})
        self.assertEqual(now["false_at"], [61, 88])
        # Gaps 24 and 25 fall on opposite sides of the chain boundary.
        merged = m.replay(t, valid, events, raw, rule="merge24_same_raw")
        self.assertEqual(merged["matches"], {65: 63, 117: 116, 200: 200})
        self.assertEqual(merged["counts"]["issued"], 3)
        clock = policy.Clock(2015, len(t) + 63, valid, synthetic=True)
        other = policy.replay(clock, events, ~valid, raw, rule="merge24_same_raw")
        self.assertEqual(other.hit, merged["matches"])
        self.assertEqual(other.first[65], 61)
        self.assertEqual(other.hit[65], 63)

    def test_trigger_sets_and_threshold_candidates(self):
        rng = np.random.default_rng(515)
        t = self.t
        for i in range(24):
            events = np.arange(64 + i, 322, 31)
            eligible = rng.random(len(t)) > .2
            # Repeated values test the policy for inseparable ties.
            score = rng.integers(0, 12 + i, size=len(t)) / 36
            raw = (score >= .23) & eligible
            gate = rng.random(len(t)) < .15
            clock = policy.Clock(2015, len(t) + 63, eligible, synthetic=True)
            for rule in ("cool3", "merge24_same_raw"):
                a = m.replay(t, eligible, events, raw, rule=rule)
                b = policy.replay(clock, events, gate, raw, rule=rule)
                self.assertEqual(a["matches"], b.hit)
                self.assertEqual(set(a["false_at"]), b.false)
                for k, v in a["counts"].items():
                    self.assertEqual(v, b.counts[k], (i, k, rule))
            lead = np.full(len(t), 99)
            for e in events:
                keep = (e - t >= -1) & (e - t <= 4)
                lead[keep] = (e - t)[keep]
            one = m.choose(t, eligible, events, score)
            two = audit.select_threshold(t, eligible, score, lead)
            self.assertEqual(one["reason"], two["reason"])
            self.assertEqual(one["best"]["c"], float(two["selected"]["c"]))
            for a, b in zip(one["trials"], two["candidates"], strict=True):
                for k in b:
                    self.assertEqual(a[k], float(b[k]) if k == "c" else b[k], (i, k))

    def test_disabled_cutoff_and_ties(self):
        t, ok = self.t, self.valid
        events = np.array([80, 119])
        values = np.ones(len(t)) / 2
        trial = m.choose(t, ok, events, values)
        self.assertEqual(trial["reason"], "no_feasible_trigger")
        self.assertTrue(np.isinf(trial["best"]["c"]))
        self.assertEqual(trial["trials"][1]["raw"], len(t))
        self.assertFalse(trial["trials"][1]["budget_ok"])
        self.assertEqual(m.choose(t, ok, events, values * 0)["reason"], "no_positive_score")
        self.assertEqual(m.choose(t, ~ok, events, values)["reason"], "no_opportunity")

    def test_tied_precision_and_empty_bins(self):
        y = np.array([True, False, True, False])
        p = np.array([.8, .8, .5, .1])
        for order in ([0, 1, 2, 3], [1, 0, 2, 3]):
            self.assertAlmostEqual(m.ap(p[order], y[order]), (.5 + 2/3)/2)
        self.assertIsNone(m.ap(p, y & False))
        bins = m.reliability(np.array([0., .01, .8, 1.]), y)
        self.assertEqual([x["n"] for x in bins], [1, 1, 0, 0, 0, 0, 0, 2])
        self.assertIsNone(bins[2]["frequency"])

    def test_eligibility_and_already_crossed(self):
        t = self.t
        valid = t >= 69
        events = np.array([65, 95])
        self.assertEqual(m.denominators(t, valid, events),
                         dict(n_events=2, n_eligible=int(valid.sum()), n_positive_hours=2, n_positive_events=1))
        z = np.full(len(t), -45.)
        z[t == 96] = -50.
        pred = {k: np.zeros(len(t)) for k in (*m.MASS, "E", "H")}
        pred["R"] = (z <= -50.).astype(float)
        pred["remaining"] = 1 - pred["R"]
        pred.update(location=z.copy(), scale=np.ones(len(t)))
        d, bins = m.metrics(t, valid, events, pred, z=z)
        self.assertEqual(d["brier_R"], 0)
        self.assertAlmostEqual(d["brier_E"], 2 / valid.sum())
        self.assertAlmostEqual(d["brier_H"], 3 / valid.sum())
        self.assertEqual(d["coverage90"], 1.)
        self.assertEqual(sum(r["n_pos"] for r in bins["R"]), 1)
        pred["p1"][0] = .01
        with self.assertRaises(ValueError):
            m.metrics(t, valid, events, pred, z=z)

    def test_clock_holes_and_ineligible_issues(self):
        t, ok = self.t.copy(), self.valid.copy()
        ok[4] = False
        events = np.array([66, 91])
        with self.assertRaises(ValueError):
            m.replay(t, ok, events, ~ok)
        t[3] += 1
        with self.assertRaises(ValueError):
            m.replay(t, ok, events, ok)
