"""Decision-policy tests. All inputs are generated, never historical forecasts."""
from dataclasses import replace
from math import inf
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from conditional_alert import policy as p
from conditional_alert.tests.synthetic import forecast, mask, supported, history, inputs, synthetic_year
from conditional_alert.development import assess_year, uncertainty
from conditional_alert.ranking import SYSTEM_FIELDS, annual_checks, judge, paired_interval, rank_key


class WaitTests(TestCase):
    def test_pre_action_and_independent_local_branch(self):
        f = forecast(positive=[61, 62, 63, 64])
        q = p.forward_labels(f, [65])
        self.assertEqual(q.pre_free[:4].tolist(), [True, False, False, True])
        self.assertEqual(q.fired[:4].tolist(), [True, False, False, True])
        self.assertEqual((q.s[0], q.reward[0], q.e[0]), (62, -.5, -1))
        self.assertTrue(np.isnan(q.reward[1:3]).all())
        self.assertFalse(q.fired[1])  # s=62 fired only in t=61's branch
        self.assertEqual(q.reason[1], "cooldown")

    def test_second_if_first_ineligible_and_t_negative(self):
        q = p.forward_labels(forecast(positive=[62, 63], ineligible=[62]), [65])
        self.assertEqual((q.s[0], q.reward[0], q.e[0]), (63, 1.25, 65))
        self.assertEqual(q.reason[1], "ineligible")
        self.assertTrue(np.isnan(q.reward[1]))
        self.assertTrue(q.included[0] and not q.fired[0])
        self.assertEqual(q.reward[2], 0.)

    def test_end_followup_and_zero_lead(self):
        q = p.forward_labels(forecast(n=70, positive=[67]), [69])
        self.assertEqual((q.s[4], q.e[4], q.reward[4]), (67, 69, 1.25))
        self.assertEqual(q.reason[-2:].tolist(), ["year_end"]*2)
        self.assertTrue(np.isnan(q.reward[-2:]).all())
        self.assertTrue(q.fired[-1])
        q = p.forward_labels(forecast(n=70, positive=[63]), [63])
        self.assertEqual(q.reward[:2].tolist(), [.25, .25])
        self.assertEqual(p.support([q])["hit_events"], 1)

    def test_no_events_no_wait_zero_not_invalid(self):
        q = p.forward_labels(forecast(n=70), [])
        w = p.fit_wait(2015, [q])
        self.assertEqual(w.status, "no_wait_support")
        self.assertEqual(w.stats["decision"], 5)
        self.assertEqual(w.stats["no_trigger_rate"], 1.)
        self.assertIn("all_zero", w.reasons)
        self.assertEqual(w.stats["issues"], 0)
        self.assertTrue((w.predict(forecast(2015, "evaluation")) == 0).all())
        none = p.forward_labels(forecast(n=70, ineligible=range(61, 68)), [])
        self.assertIn("no_rows", p.fit_wait(2015, [none]).reasons)
        self.assertIsNone(p.support([none])["positive_rate"])

    def test_calendar_gap_not_zero(self):
        present = np.ones(260, bool)
        present[70] = False
        q = p.forward_labels(forecast(), [], available=present)
        self.assertEqual(p.support([q])["gap"], 5)
        self.assertTrue(np.isnan(q.reward[q.reason == "gap"]).all())
        with self.assertRaises(p.Invalid):
            p.fit_wait(2015, [q])

    def test_ridge_by_independent_augmented_lstsq(self):
        q = supported()
        w = p.fit_wait(2015, [q])
        self.assertEqual(w.status, "ok")
        self.assertEqual([w.stats[x] for x in ("nonzero", "issues", "hit_events",
                         "false_issues", "zero_lead_events", "early_events")], [12, 6, 3, 3, 1, 2])
        self.assertEqual(w.scale[9], 0.)  # near-constant Bz
        z = (q.x-q.x.mean(axis=0))/np.where(q.x.std(axis=0) < 1e-8, 1., q.x.std(axis=0))
        z[:, q.x.std(axis=0) < 1e-8] = 0.
        matrix = np.vstack([np.column_stack([np.ones(len(z)), z]),
                            np.column_stack([np.zeros(11), np.eye(11)*np.sqrt(10)])])
        y = np.r_[q.reward[q.included], np.zeros(11)]
        expected = np.linalg.lstsq(matrix, y, rcond=None)[0]
        np.testing.assert_allclose(np.r_[w.intercept, w.coef], expected, atol=1e-12)
        self.assertEqual(p.fit_wait(2016, [q, supported(2014)]).stats["hit_events"], 6)
        for x, bound in ((2., 1.25), (-2., -.5)):
            self.assertTrue((replace(w, intercept=x, coef=np.zeros(11)).predict(
                forecast(2015, "evaluation")) == bound).all())

    def test_support_thresholds_independent_and_exact(self):
        stats = p.support([supported()])
        for name, value, reason in (("hit_events", 2, "hit_events_lt3"),
                                    ("false_issues", 2, "false_issues_lt3"),
                                    ("nonzero", 9, "nonzero_lt10"),
                                    ("reward_values", 1, "one_value")):
            self.assertEqual(p.lack_of_support(dict(stats, **{name: value})), (reason,))
        self.assertEqual(p.lack_of_support(dict(stats, nonzero=10)), ())

    def test_missing_upstream_nonfinite_or_solve_failure(self):
        q = supported()
        for bad in ([], [supported(2014)], [q, q]):
            with self.assertRaises(p.Invalid):
                p.fit_wait(2015, bad)
        with patch("numpy.linalg.solve", side_effect=np.linalg.LinAlgError("example")):
            with self.assertRaises(p.Invalid):
                p.fit_wait(2015, [q])
        f = forecast()
        for val in (np.nan, np.inf, -.1, 2.):
            a = f.mass.copy()
            a[0, 0] = val
            with self.assertRaises(p.Invalid):
                replace(f, mass=a)

    def test_cutoff_and_keys(self):
        f = forecast()
        for key, value in [("fit_through", 2013), ("view", "known_Z"), ("track", "HIST"),
                           ("fit_from", 2011), ("quadrature", 64), ("status", "invalid"),
                           ("input_hash", "bad")]:
            with self.assertRaises(p.Invalid):
                replace(f, source=replace(f.source, **{key: value}))
        k = f.clock
        utc = [p.stamp(k.year, h) for h in k.hours]
        k.verify_keys([k.year]*k.size, utc)
        with self.assertRaises(p.Invalid):
            k.verify_keys([k.year]*k.size, utc[1:]+utc[-1:])
        with self.assertRaises(p.Invalid):
            forecast(2022, "evaluation")
        with self.assertRaises(p.Invalid):
            p.forward_labels(forecast(2014, "validation"), [])

    def test_prefix_independent_of_future_predictions_and_eligibility(self):
        w = p.fit_wait(2015, [supported()])
        f = forecast(2015, "evaluation", positive=[61, 67, 75])
        altered = forecast(2015, "evaluation", positive=[61, 67, 68, 80], ineligible=[69, 75])
        v1, v2 = w.predict(f), w.predict(altered)
        np.testing.assert_array_equal(v1[:7], v2[:7])
        raw, new = mask(260, [64, 70]), mask(260, [64, 71])
        a = p.actions(f, raw, v1, .3, 1., .50)
        b = p.actions(altered, new, v2, .3, 1., .50)
        np.testing.assert_array_equal(a.raw[:7], b.raw[:7])
        early = p.replay(f.clock, [69], raw, a.raw)
        late = p.replay(altered.clock, [73], new, b.raw)
        self.assertEqual({t for t in early.issued if t <= 67}, {t for t in late.issued if t <= 67})


class ScoreTests(TestCase):
    def evaluate(self, events, times, rule="cool3", gate=()):
        k = forecast().clock
        return p.replay(k, events, mask(k.n, gate), mask(k.n, times), rule)

    def test_cool2_cool3_stale_soon_and_bad_including_blocked(self):
        s = self.evaluate([65], [61, 62, 63, 64, 66, 67], gate=[61])
        self.assertEqual(s.issued, {61, 64, 67})
        self.assertEqual(s.hit, {65: 64})
        self.assertEqual(s.bad, {61, 62, 66, 67})
        self.assertEqual((s.counts["stale"], s.counts["soon"], s.counts["g_false"],
                          s.counts["other_false"]), (1, 2, 1, 1))

    def test_chain_transitivity_and_two_events_once(self):
        for rule in p.RULES[1:]:
            q = self.evaluate([86, 111], [61, 85, 109, 134, 158], rule, gate=[158])
            self.assertEqual(q.issued, {61, 134})
            self.assertEqual(q.hit, {86: 85})
            self.assertEqual(q.first, {86: 61})
            self.assertEqual(q.false, {134})
            self.assertEqual(q.blocked, {111})
            self.assertEqual(q.counts["g_false"], 0)

    def test_event_window_boundaries_and_whole_denominator(self):
        for lead in (-1, 0, 1, 2, 3, 5, 6):
            q = self.evaluate([24, 80, 259], [80-lead])
            self.assertEqual(q.counts["early"], int(lead in (1, 2)))
            self.assertEqual(q.counts["two"], int(lead == 2))
            self.assertEqual(q.counts["hits"], int(0 <= lead <= 2))
            self.assertEqual(q.counts["soon"], int(3 <= lead <= 5))
            self.assertEqual(q.counts["n_events"], 3)
        self.assertEqual(self.evaluate([259], [257]).early, {259})

    def test_early_false_blocks_true_j_and_filtered_not_blocked(self):
        f = forecast(2015, "evaluation", positive=[61], risk={98: .5})
        for end, lost in [([], 1), ([65], 0)]:
            j = mask(260, [63, 98, *end])
            a = p.actions(f, j, np.zeros(197), .5, 1.5, .5)
            base = self.evaluate([65, 100], [63, 98, *end])
            q = self.evaluate([65, 100], [61, 63, *end])
            counts, notes = p.j_effects(base, q, a)
            self.assertEqual(counts["j_blocked_hits"], 1)
            self.assertEqual(counts["j_blocked_early"], 1)
            self.assertEqual(counts["j_lost_hits"], lost)
            self.assertEqual(counts["j_lost_early"], 1)
            self.assertEqual(counts["lost_vs_j"], 2)
            self.assertEqual(q.blocked, {65})
            self.assertEqual(notes[0]["cause"], "R_filter")
            self.assertEqual((notes[1]["blocker"], notes[1]["source"], notes[1]["blocker_false"]),
                             (61, "add", True))

    def test_blocked_original_recovered_by_earlier_add(self):
        f = forecast(2015, "evaluation", positive=[63])
        a = p.actions(f, mask(260, [64]), np.zeros(197), .5, 1., .5)
        d, notes = p.j_effects(self.evaluate([65], [64]), self.evaluate([65], [63, 64]), a)
        self.assertEqual((d["j_blocked_early"], d["j_lost_early"], d["j_lost_hits"]), (1, 0, 0))
        self.assertFalse(notes[0]["blocker_false"])

    def test_raw_noV_noU_strict_and_equality(self):
        f = forecast(2015, "evaluation", scores={61: .25, 62: .5, 63: .5}, risk={64: .5})
        v = f.U.copy()
        j = mask(260, [64, 65])
        def view(name, c=.25, perturb="base"):
            act = p.actions(f, j, v, c, 1., .5, name, perturb)
            return set(f.clock.hours[act.raw])
        self.assertEqual(view("main"), {65})  # strict U > V, R < r
        self.assertEqual(view("noV"), {62, 63, 65})
        self.assertEqual(view("noU"), {61, 62, 63, 65})
        self.assertEqual(view("add_only"), {64, 65})
        self.assertEqual(view("cancel_only"), {65})
        self.assertEqual(view("main", inf, "mc-"), {65})
        self.assertEqual(view("main", inf, "r+"), {64, 65})
        with self.assertRaises(p.Invalid):
            p.actions(f, j, v, .25, 1.1, .5)


class ThresholdTests(TestCase):
    def point(self, scores, events=(70,), ineligible=()):
        f = forecast(2014, "validation", scores=scores, ineligible=ineligible)
        return p.validation_point(f, events, mask(f.clock.n))

    def test_no_opportunity_no_score_and_off_wins(self):
        for scores, events, status in [({68: .8}, [], "no_opportunity"),
                                       ({}, [70], "no_positive"),
                                       ({80: .8}, [70], "off_wins")]:
            q = self.point(scores, events)
            self.assertEqual((q.c, q.status, q.report.counts["issued"]), (inf, status, 0))
            self.assertEqual(q.report.counts["n_events"], len(events))
        self.assertEqual(self.point({70: .8}, ineligible=(68, 69)).c, inf)
        self.assertEqual(self.point({70: .8}).c, .8)  # 0h hit when early opportunity exists

    def test_ties_overflow_and_distinct_score_limit(self):
        q = self.point(dict.fromkeys(range(61, 166), .8))
        self.assertEqual((q.c, q.status, q.trials[1]["raw"]), (inf, "no_feasible", 105))
        z = self.point({**dict.fromkeys(range(61, 166), .5), 68: .8})
        self.assertEqual(z.c, .8)
        self.assertEqual(z.report.raw, {68})
        many = self.point({t: t/260 for t in range(61, 240)})
        self.assertEqual(len(many.trials), 105)
        self.assertEqual(many.trials[-1]["c"], (239-103)/260)

    def test_false_budget_and_lexicographic_priority(self):
        eleven = {**{t: .5 for t in range(80, 113, 3)}, 68: .5}
        self.assertEqual(self.point(eleven).c, inf)
        eleven.pop(80)
        q = self.point(eleven)
        self.assertEqual((q.c, q.report.counts["false"]), (.5, 10))
        self.assertEqual(self.point({68: .8, 69: .7, 80: .6}).c, .8)
        self.assertEqual(self.point({70: .8, 68: .7, 80: .6}).c, .7)

    def test_validation_combo_is_diagnostic(self):
        b, v, t, vh, th = inputs(2015)
        vh = replace(vh, j=mask(v.clock.n, v.clock.hours[v.clock.eligible][:105]))
        out = assess_year(2015, b, v, t, vh, th)
        q = next(q for q in out.rows if q["role"] == "candidate")
        self.assertTrue(q["val11_budget_ok"])
        self.assertEqual(q["val_combo_raw"], 105)
        self.assertFalse(q["val_combo_within_104_10"])
        self.assertEqual(q["status"], "ok")
        q = next(q for q in synthetic_year(2015, missing_j=True).rows if q["role"] == "candidate")
        self.assertIsNone(q["val_combo_within_104_10"])
        self.assertIn("val_combo_NA", q["fail_codes"])

    def test_model_threshold_mismatch_and_missing_b_preserve_na(self):
        b, v, t, vh, th = inputs(2015)
        for out in (assess_year(2015, [], v, t, vh, th),
                    assess_year(2015, b, v, t, vh, th, model_point={"c": .9})):
            q = [q for q in out.rows if q["role"] == "candidate"]
            self.assertEqual(len(q), 9)
            self.assertTrue(all(x["early"] is None and x["wait_status"] == "invalid" and
                                x["n_events"] == 5 for x in q))
            self.assertEqual(out.rows[1]["hits"], 3)
            self.assertTrue(out.errors)

    def test_noV_full_year_replay_can_change_next_true_warning(self):
        b, v, t, vh, th = inputs(2015)
        v = forecast(2014, "validation", scores={68: .2}, ineligible=range(72, 96))
        t = forecast(2015, "evaluation", scores={61: .286})
        th = history(t, [65], a=[63], j=[63])
        self.assertGreater(t.U[0], 0.)
        self.assertGreater(p.fit_wait(2015, b).predict(t)[0], t.U[0])
        out = assess_year(2015, b, v, t, vh, th)
        q = next(q for q in out.rows if q["role"] == "candidate")
        self.assertEqual((q["d_early_noV"], q["d_hits_noV"], q["d_false_noV"]), (1, 1, -1))
        self.assertTrue(any(x["ref"] == "noV" and x["d_early"] == 1 for x in out.events))
        self.assertTrue(any(x["ref"] == "noV" and x["t"] == 61 for x in out.false_changes))

    def test_mc_shifts_after_multiplier_and_zero_disabled(self):
        f = forecast(2015, "evaluation", scores={61: .588, 62: .612, 63: .6})
        def raw(c, shift):
            a = p.actions(f, mask(260), np.zeros(f.clock.size), c, 1.5, .25, "main", shift)
            return set(f.clock.hours[a.raw])
        self.assertEqual(raw(.4, "mc+"), {62})
        self.assertEqual(raw(.4, "mc-"), {62, 63})  # .588 is below 1.5*.4-.01, above 1.5*(.4-.01)
        self.assertEqual(raw(.001, "mc-"), {61, 62, 63})
        self.assertFalse(raw(inf, "mc-"))


class JudgeTests(TestCase):
    @staticmethod
    def grid():
        rows = []
        for m, r in p.GRID:
            for y in p.DEV:
                for name in p.SHIFTS:
                    rows.append(dict(year=y, fold=f"F{y}", period="dev", rule="cool3", variant="main",
                        role="candidate" if name == "base" else "perturbation", model="J+11",
                        m=m, r=r, perturb=name, status="ok", wait_status="ok", val11_budget_ok=True,
                        val_combo_within_104_10=False, early=4, hits=6, false=8, raw_bad=12, raw=32,
                        d_early_a=1, d_hits_a=0, d_gfalse_a=0, d_otherfalse_a=0, d_rawbad_a=0,
                        d_false_j=0, d_hits_j=0, d_early_j=-1))
        return rows

    def test_rank_ties_and_j_false_distinct_from_strict_j(self):
        summary, trials, decision = judge(self.grid())
        self.assertEqual((len(summary), len(trials)), (9, 36))
        self.assertEqual(decision["candidate_for_hub_review"], {"m": 1.5, "r": .75})
        self.assertEqual(decision["rank_one"]["j_strict_fail_years"], 7)
        self.assertEqual(decision["rank_one"]["loo_min_a"], 6)
        self.assertFalse(decision["frozen"])
        self.assertFalse(decision["station_attribution"])

    def test_rank_order_and_diagnostic_first_does_not_promote_second(self):
        rows = self.grid()
        for q in rows:
            if q["m"] == 1.5 and q["r"] == .75 and q["perturb"] == "base":
                q["d_hits_j"] = -1
        summary, _, d = judge(rows)
        self.assertEqual(d["status"], "diagnostic_only")
        self.assertIsNone(d["candidate_for_hub_review"])
        self.assertTrue(next(x for x in summary if x["rank"] == 2)["development_pass"])
        first = d["rank_one"]
        for col, sign in zip(("a_fail_years", "j_false_years", "gain_years", "stable",
                              "loo_min_a", "early", "hits", "false", "raw_bad", "m", "r"),
                             [-1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1]):
            self.assertGreater(rank_key(dict(first, **{col: first[col]+sign})), rank_key(first))

    def test_perturbation_checks_only_A_and_cap(self):
        rows = self.grid()
        for q in rows:
            if q["perturb"] != "base":
                q["d_false_j"] = 100
                if q["perturb"] == "r+" and q["year"] == 2017:
                    q["d_rawbad_a"] = 1
        _, trials, d = judge(rows)
        self.assertEqual(d["rank_one"]["stable"], 3)
        self.assertTrue(d["development_pass"])
        self.assertEqual(sum(q["passed"] for q in trials), 27)
        for q in rows:
            if q["perturb"] == "mc-":
                q["raw"] = 105
        d = judge(rows)[2]
        self.assertEqual((d["rank_one"]["stable"], d["status"]), (2, "diagnostic_only"))

    def test_actual_cap_eliminates_no_truncation(self):
        rows = self.grid()
        for q in rows:
            if q["perturb"] == "base" and q["year"] == 2017:
                q["raw"] = 104 if q["m"] == 1 else 105
        self.assertEqual(judge(rows)[2]["rank_one"]["m"], 1.)
        for q in rows:
            if q["perturb"] == "base":
                q["raw"] = 105
        d = judge(rows)[2]
        self.assertEqual(d["status"], "all_eliminated")
        self.assertIsNone(d["rank_one"])

    def test_missing_invalid_late_and_duplicate(self):
        rows = self.grid()
        self.assertEqual(judge(rows[:-1])[2]["status"], "insufficient_evidence")
        with self.assertRaises(p.Invalid):
            judge([*rows, rows[0]])
        with self.assertRaises(p.Invalid):
            judge([*rows, dict(rows[0], year=2022)])
        rows[0]["status"] = "invalid"
        self.assertIsNone(judge(rows)[2]["rank_one"])

    def test_year_boundaries_and_bootstrap(self):
        q = self.grid()[0]
        self.assertTrue(annual_checks(q)["j_false_ok"])
        self.assertFalse(annual_checks(q)["j_year_ok"])
        for key in ("d_early_a", "d_hits_a", "d_gfalse_a", "d_otherfalse_a", "d_rawbad_a"):
            change = -1 if key in ("d_early_a", "d_hits_a") else 1
            self.assertFalse(annual_checks(dict(q, **{key: change}))["a_year_ok"])
        d = paired_interval(dict.fromkeys(p.DEV, 1))
        self.assertEqual((d["q025"], d["q975"], d["loo_min"]), (7, 7, 6))

    def test_full_grid_and_sensitivity(self):
        output = [synthetic_year(y, no_support=True) for y in p.DEV]
        all_rows = [q for out in output for q in out.rows]
        self.assertTrue(all(not out.errors for out in output))
        self.assertEqual(len(all_rows), 7*(81+45*2+6))
        self.assertEqual(len([q for q in all_rows if q["role"] == "candidate"]), 63)
        self.assertTrue(all(tuple(q) == SYSTEM_FIELDS for q in all_rows))
        self.assertEqual(len(set(SYSTEM_FIELDS)), 62)
        mains = [q for q in all_rows if q["variant"] == "main" and q["perturb"] == "base"]
        self.assertTrue(all(q["wait_status"] == "no_wait_support" and
                            q["d_early_noV"] == q["d_hits_noV"] == q["d_false_noV"] == 0
                            for q in mains))
        self.assertEqual(judge(all_rows)[2]["status"], "diagnostic_only")
        self.assertEqual(len(uncertainty(output)), 9*6*4)
        counts = {q["rule"]: q["raw"] for q in mains if q["year"] == 2015 and q["r"] == .5}
        self.assertEqual(counts["cool3"], counts["merge24_same_raw"])
        def raw_times(rule):
            return {q["t"] for q in output[0].actions if q["rule"] == rule and
                    q["r"] == .5 and q["m"] == 1. and q["variant"] == "main"}
        self.assertEqual(raw_times("cool3"), raw_times("merge24_same_raw"))
        self.assertEqual(raw_times("cool3"), {61, 63, 98, 156, 158})
        self.assertEqual(raw_times("merge24_legacy"), {61, 64, 98, 129, 156})


class ClockPerturbationTests(TestCase):
    def test_unavailable_dst_and_future_station_wind_do_not_move_action(self):
        # A synthetic clock probe. Upstream sensor-to-model invariance must still be
        # checked separately with the actual data and forecast releases.
        n = 170
        pivot = 92
        w = p.fit_wait(2015, [supported()])
        t = np.arange(61, n-2)

        def probe(dst, wind, station):
            eligible = np.array([np.all(dst[h-25:h-1] > -50.) for h in t])
            k = p.Clock(2015, n, eligible, True)
            old = forecast(2015, "evaluation", n=n)
            vis = np.column_stack((dst[t-2], dst[t-2]-dst[t-8], wind[t-1], np.maximum(-wind[t-1], 0.)))
            mass = old.mass.copy()
            mass[:, 2] = np.where((station[t-1] > 0) | (wind[t-1] < -5.), .75, .1)
            mass[:, -1] = 1.-mass[:, 2]
            f = p.Forecast(k, old.source, mass, vis)
            j = (station[t-1] > 1.) & eligible
            v = w.predict(f)
            a = p.actions(f, j, v, .3, 1., .50)
            issued = p.replay(k, [], mask(n), a.raw).issued
            return f.features(), v, a.raw, issued

        dst, wind, station = np.zeros((3, n))
        station[pivot-1] = 1.
        before = probe(dst, wind, station)
        dst[pivot-1:] = -50.
        wind[pivot:] = -12.
        station[pivot:] = 3.
        after = probe(dst, wind, station)
        for a, b in zip(before[:3], after[:3]):
            np.testing.assert_array_equal(a[t <= pivot], b[t <= pivot])
        self.assertIn(pivot, before[3])
        self.assertEqual(before[3], after[3])
        self.assertFalse(np.array_equal(before[0][t > pivot], after[0][t > pivot]))

    def test_multiple_changes_across_cooldowns(self):
        # An addition can suppress a true alert, then free a different hour.
        f = forecast(2015, "evaluation", positive=[61])
        j = mask(260, [63, 64, 66, 67, 69])
        act = p.actions(f, j, np.zeros(197), .5, 1., .5)
        before = p.replay(f.clock, [65], mask(260), j)
        after = p.replay(f.clock, [65], mask(260), act.raw)
        self.assertEqual(before.issued, {63, 66, 69})
        self.assertEqual(after.issued, {61, 64, 67})
        notes, ledgers = p.j_effects(before, after, act)
        self.assertEqual(notes["j_lost_early"], 0)
        self.assertTrue(ledgers[0]["blocker_false"])
