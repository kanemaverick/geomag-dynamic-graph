"""Offline: python3 -B test_detector.py [-v] [--delivered] [--reference]."""
import csv
import sys
import unittest

import detector as d
import numpy as np
import run

DELIVERED = "--delivered" in sys.argv
if DELIVERED:
    sys.argv.remove("--delivered")
REFERENCE = "--reference" in sys.argv
if REFERENCE:
    sys.argv.remove("--reference")


class DetectorTest(unittest.TestCase):
    def test_no_future_inputs_even_at_trigger_or_cooldown(self):
        rng = np.random.default_rng(451)
        f = rng.normal(size=(200, 3))
        dst = np.zeros(200)
        dst[[64, 136]] = -50
        before = d.signals(f)
        original_mask = d.eligible(dst)
        for i in (59, 62, 63, 64, 87, 88, 135, 161, 173):
            other, changed = f.copy(), dst.copy()
            other[i+1:] *= -300
            changed[i+1:] = -100
            mask = d.eligible(changed)
            np.testing.assert_array_equal(original_mask[:i+1], mask[:i+1])
            for key, newer in d.signals(other).items():
                np.testing.assert_array_equal(before[key][:i+1], newer[:i+1])
                initial = d.issue(before[key], original_mask, 0)[1]
                later = d.issue(newer, mask, 0)[1]
                self.assertEqual([t for t in initial if t <= i], [t for t in later if t <= i])

    def test_linear_quantile_training_eligible_only(self):
        f = np.arange(150*3, dtype=float).reshape(150, 3)
        mask = d.eligible(np.zeros(100))
        self.assertEqual(np.flatnonzero(mask).tolist(), list(range(59, 97)))
        def fit():
            return d.freeze(d.signals(f[:100]), mask)
        q = fit()
        self.assertAlmostEqual(q["density"], 3*(59+37*.99))
        self.assertEqual(q["jump"], 3.)
        f[100:] = 1e12
        f[97:100] = 2e10
        f[:58] = -1e10
        self.assertEqual(fit(), q)

    def test_grid_gaps_and_split_reset(self):
        f = np.arange(30, dtype=float).reshape(10, 3)
        f[4, 0] = np.nan
        x = d.signals(f)
        self.assertEqual(np.flatnonzero(np.isnan(x["jump"])).tolist(), [0, 4, 5])
        self.assertTrue(np.isnan(d.signals(f[6:])["jump"][0]))
        with self.assertRaises(ValueError):
            d.issue(x["jump"], np.ones(10, bool), 0)
        with self.assertRaises(ValueError):
            d.freeze(x, np.ones(10, bool))

    def test_24h_no_missing_no_repeated_crossing(self):
        dst = np.zeros(200)
        dst[[24, 25, 49, 74, 99, 130, 160]] = -50
        dst[106] = np.nan
        dst[156] = np.inf
        self.assertEqual(d.crossings(dst).tolist(), [24, 74, 99])
        self.assertFalse(d.ready(dst)[72])
        self.assertTrue(d.ready(dst)[73])
        self.assertFalse(d.ready(dst)[74])
        self.assertFalse(d.eligible(dst)[129])

    def test_inclusive_threshold_fixed_cooldown(self):
        x = np.array([1, 3, 3, 3, 3, 0, 0, 3, 3, 3, 3.])
        mask = np.ones(len(x), dtype=bool)
        mask[2] = False
        self.assertEqual(d.issue(x, mask, 3), (7, [1, 4, 7, 10]))

    def test_matching_earliest_unused_and_boundaries(self):
        hits, m = d.score([0, 3, 6, 9], [0, 3, 4, 5, 8, 13])
        self.assertEqual(hits, {0: 3, 3: 4, 6: 8})
        self.assertEqual([m[f"lead_end_{i}h"] for i in [1, 2, 3]], [1, 1, 1])
        self.assertEqual((m["misses"], m["false_alarms"]), (3, 1))
        self.assertEqual((m["pod"], m["far"], m["csi"]), (.5, .25, 3/7))
        self.assertEqual(m["mean_lead_start_h"], 1.)
        self.assertEqual(d.score([0, 1], [2])[0], {0: 2})

    def test_no_alert_is_missing_far_and_lead(self):
        _, m = d.score([], [20])
        self.assertEqual(m["misses"], 1)
        self.assertIsNone(m["far"])
        self.assertIsNone(m["mean_lead_end_h"])
        self.assertIsNone(m["mean_lead_start_h"])
        self.assertIsNone(d.score([], [])[1]["csi"])
        self.assertIsNone(d.score([1], [])[1]["pod"])
        self.assertEqual(d.score([10], [11])[1]["mean_lead_start_h"], 0.)

    def test_peak_excludes_event_and_keeps_signed_ties(self):
        p = d.peak(np.array([77, -1, -3, -1, 99]), 4)
        self.assertEqual((p["peak"], p["peak_lag_h"]), (-1, -3))
        with self.assertRaises(ValueError):
            d.peak(np.array([np.nan, 2, 3, 4]), 3)

    def test_same_resampled_events_in_both_columns(self):
        x = np.array([[1., 9.], [4., 6.], [9., 1.], [8., 2.]])
        ci = d.paired_ci(x)
        np.testing.assert_allclose(ci[:, 0] + ci[::-1, 1], 10.)
        np.testing.assert_array_equal(ci, d.paired_ci(x))


@unittest.skipUnless(DELIVERED, "optional read-only audit via --delivered")
class PublishedTest(unittest.TestCase):
    def read_table(self, name):
        with (run.OUT / f"{name}.csv").open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_independent_hour_loop(self):
        # Separate implementation with literal windows and direct feature indexing.
        mask, obs = run.delivered_observations()
        f = run.load_features()
        def values(t):
            return (f[t, 0]-f[t-1, 0], f[t, 0], f[t, 1]-f[t-1, 1], f[t, 2])
        names = ("jump", "density", "residual_jump", "amplitude")
        train = np.array([values(t) for t in np.flatnonzero(mask)])
        line = np.quantile(train, 0.99, axis=0, method="linear")
        alerts = self.read_table("alerts")
        all_events = self.read_table("events")
        summary = self.read_table("alert_summary")
        for split, (lo, hi) in run.SPLITS.items():
            dst = obs[lo-run.VAL:hi-run.VAL]
            rows = [r for r in all_events if r["split"] == split]
            events = [t+lo for t in range(24, len(dst))
                      if dst[t] <= -50 < min(dst[t-24:t])]
            self.assertEqual(events, [int(r["event_t_idx"]) for r in rows])
            issued = [[] for _ in names]
            n = 0
            for i in range(59, len(dst)-3):
                if min(dst[i-23:i+1]) <= -50:
                    continue
                n += 1
                for j, v in enumerate(values(i+lo)):
                    if v >= line[j] and (not issued[j] or i+lo-issued[j][-1] > 2):
                        issued[j].append(i+lo)
            for j, key in enumerate(names):
                group = [r for r in alerts if r["split"] == split and r["signal"] == key]
                self.assertEqual(issued[j], [int(r["issue_t_idx"]) for r in group])
                m, = [r for r in summary if r["split"] == split and r["signal"] == key]
                self.assertEqual(n, int(m["n_at_risk_hours"]))
                self.assertEqual(float(m["threshold"]), line[j])
                for row, e in zip(rows, events):
                    lead = [e-t for t in issued[j] if 1 <= e-t <= 3]
                    self.assertEqual(row[key+"_lead_end_h"], str(lead[0]) if lead else "")
                    self.assertEqual(row[key+"_lead_start_h"], str(lead[0]-1) if lead else "")
                    self.assertEqual(row[key+"_outcome"], "hit" if lead else "miss")
                    self.assertEqual(row[key+"_release_utc"], run.utc(e-lead[0]+1) if lead else "")

    def test_pairing_and_bootstrap(self):
        rows = self.read_table("pair_peaks")
        self.assertEqual(len(set(r["event_t_idx"] for r in rows)), 49)
        rng = np.random.default_rng(20261223)
        draws = rng.integers(49, size=(10000, 49))
        for summary in self.read_table("paired_ci"):
            key = summary["control"]
            diffs = np.array([max(float(r["j_m"+str(l)]) for l in (3, 2, 1)) -
                              max(float(r[key+"_j_m"+str(l)]) for l in (3, 2, 1)) for r in rows])
            ci = np.percentile(diffs[draws].mean(axis=1), [2.5, 97.5])
            np.testing.assert_allclose(ci, [float(summary["ci95_low"]), float(summary["ci95_high"])],
                                       atol=1e-14, rtol=0)

    @unittest.skipUnless(REFERENCE, "optional model comparison via --reference")
    def test_reference_counts_and_utc_event_sets(self):
        # Read the public reference after scoring, never during the forecasting run.
        def reference(name):
            path = run.EVIDENCE / "model/final_test" / f"warning_at_risk_3h_cooldown_{name}.csv"
            with path.open(encoding="utf-8") as f:
                return [r for r in csv.DictReader(f) if float(r["threshold_nT"]) == -50]
        own = self.read_table("risk_audit")[-1]
        counts = {(r["n_at_risk_hours"], r["n_events"]) for r in reference("summary")}
        self.assertEqual(counts, {(own["n_at_risk_hours"], own["n_events"])})
        events = [r["event_start_utc"][:13] for r in self.read_table("events")
                  if r["split"] == "test_2023_2024"]
        ledger = reference("ledger")
        models = {r["model"] for r in ledger}
        self.assertTrue(models)
        for model in models:
            starts = [r["event_time_utc"] for r in ledger if r["model"] == model and r["event_time_utc"]]
            self.assertEqual(events, sorted(starts), model)


if __name__ == "__main__":
    unittest.main()
