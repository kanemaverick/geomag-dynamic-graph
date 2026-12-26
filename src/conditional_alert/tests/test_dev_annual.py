"""Small constructed calendars for the public annual-table checker."""
from itertools import product
from unittest import TestCase

from conditional_alert import check_development as d


def synthetic():
    base = dict(n="10", n_eligible="1200", raw="10", raw_bad="4", issued="8", early="3", two="1",
                hits="6", missed="4", false="2", g_false="1", other_false="1")
    hist, arms, pairs, system = [], [], [], []
    for y in map(str, d.YEARS):
        for model, rule in product(("A", "J"), d.RULES):
            hist.append(dict(base, year=y, rule=rule, model=model))
        for net, view in product(d.NETWORKS, d.VIEWS):
            block = dict(year=y, mask_id=net, view=view, status="ok")
            for c, s, a in sorted(d.ARMS):
                arms.append(dict(base, **block, arm=a, seed=s, control=c, n_events="10",
                                 n_positive_hours="12", n_positive_events="7", val_c=".3",
                                 val_raw="25", val_issued="15", val_false="8", issue_rate=str(8/1200),
                                 ap=".2", brier_E=".02", brier_H=".03", brier_R=".01", coverage90=".9"))
            for c, s, a, b in sorted(d.CONTRASTS):
                pairs.append(dict(block, arm=a, seed=s, control=c, ref=b, gained="0", lost="0",
                                  d_early="0", d_hits="0", d_false="0", d_ap="0", d_brier_E="0"))
        for (m, r), rule in product(d.GRID, d.RULES):
            codes = [(v, "base") for v in d.VARIANTS]
            if rule == "cool3":
                codes += [("main", p) for p in d.SHIFTS]
            for v, p in codes:
                system.append(dict(base, year=y, rule=rule, m=str(m), r=str(r), variant=v, perturb=p,
                                   c=".3", val11_raw="25", val11_issued="15", val11_false="8",
                                   status="ok", wait_status="ok", n_events="10", early="4", gained_vs_j="1",
                                   lost_vs_j="0", j_lost_hits="0", j_lost_early="0", j_blocked_hits="1",
                                   j_blocked_early="1"))
    return hist, arms, pairs, system


class AnnualTableTests(TestCase):
    def test_tied_grid_and_minimum_improvement(self):
        hist, arms, pairs, system = synthetic()
        self.assertEqual(len(d.verify_station(arms, pairs, hist)), 88)
        label, summary = d.verify_system(system, hist, arms)
        self.assertEqual(label, "development_pass")
        self.assertEqual((summary[0]["m"], summary[0]["r"]), (1.5, .75))
        for x in system:
            if x["year"] in ("2015", "2016", "2017"):
                x.update(early="3", gained_vs_j="0")
        label, summary = d.verify_system(system, hist, arms)
        self.assertEqual(label, "diagnostic_only")
        self.assertEqual(summary[0]["d_early_a"], 4)

    def test_shifted_false_alarms_and_raw_cap(self):
        hist, arms, _, system = synthetic()
        for x in system:
            if x["year"] == "2015":
                x.update(g_false="2", other_false="0")
        label, report = d.verify_system(system, hist, arms)
        self.assertEqual(label, "diagnostic_only")
        self.assertEqual(report[0]["a_failed"], {2015: ["g_false"]})
        self.assertEqual(report[0]["j_false"], [])
        self.assertEqual(report[0]["stable"], 0)
        for x in system:
            x.update(raw="105")
        self.assertEqual(d.verify_system(system, hist, arms)[0], "all_eliminated")

    def test_refuse_missing_mismatched_and_delayed_retuning(self):
        hist, arms, pairs, system = synthetic()
        with self.assertRaises(ValueError):
            d.verify_system(system[:-1], hist, arms)
        with self.assertRaises(ValueError):
            d.verify_station(arms, pairs + pairs[:1], hist)
        first = next(x for x in arms if x["view"] == "station1")
        first["val_c"] = ".1"
        with self.assertRaises(ValueError):
            d.verify_station(arms, pairs, hist)
        first["val_c"] = ".3"
        pairs[0]["d_early"] = "1"
        with self.assertRaises(ValueError):
            d.verify_station(arms, pairs, hist)
