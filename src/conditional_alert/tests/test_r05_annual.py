"""Synthetic consistency and decision tests for the development tables."""
import unittest

from conditional_alert import check_r05 as c


def cases():
    annual, pairs, history, prev = [], [], [], []
    for y in c.YEARS:
        for rule in c.RULES:
            values = dict(n_eligible=1000, raw=20, raw_bad=10, issued=10, early=4, two=2, hits=7,
                          missed=3, false=3, g_false=1, other_false=2)
            for m in ("A", "J"):
                history.append(dict(year=y, rule=rule, model=m, n=10, **values))
            prev.append(dict(year=y, rule=rule, route="joint_path", arm="joint", view="on",
                             n_events=10, **values))
            for route, arms in c.ARMS.items():
                for a in arms:
                    row = dict(year=y, rule=rule, route=route, arm=a, view="on", n_events=10, **values)
                    if a == arms[0]:
                        row["early"] += 1
                    else:
                        pairs.append(dict(route=route, arm=arms[0], ref=a, view="on", rule=rule, year=y,
                                          gained=2, lost=1, d_early=1, d_hits=0, d_false=0))
                    annual.append(row)
    return annual, pairs, history, prev


class AnnualChecks(unittest.TestCase):
    def test_grid_duplicates_and_raw(self):
        annual, pairs, history, prev = cases()
        self.assertEqual(len(c.verify(annual, pairs, history, prev)[0]), 266)
        for bad in (annual[:-1], annual + [annual[0]], [dict(annual[0], raw=21)] + annual[1:]):
            with self.assertRaises(ValueError):
                c.verify(bad, pairs, history, prev)

    def test_infeasible_swaps_or_wrong_direction(self):
        annual, pairs, history, prev = cases()
        for change in (dict(gained=6, lost=5), dict(gained=0, lost=-1), dict(d_hits=1)):
            with self.assertRaises(ValueError):
                c.verify(annual, [dict(pairs[0], **change)] + pairs[1:], history, prev)

    def test_omitting_any_year_and_annual_alarm_budget(self):
        data, pairs, _ = c.verify(*cases())
        args = (data, pairs, "tail_head", "average")
        self.assertTrue(c.compare(*args)["favorable"])
        self.assertFalse(c.compare(*args, rule="merge24_same_raw")["favorable"])
        for y in c.YEARS[1:]:
            pairs["tail_head", "tail", "average", "on", "cool3", y]["d_early"] = 0
        self.assertFalse(c.compare(*args)["favorable"])
        row = pairs["tail_head", "tail", "average", "on", "cool3", 2021]
        row.update(d_early=1, d_false=1)
        self.assertFalse(c.compare(*args)["favorable"])
        row.update(d_false=0, d_hits=-1)
        self.assertFalse(c.compare(*args)["favorable"])

    def test_separate_historical_conditions(self):
        data, _, base = c.verify(*cases())
        x = data["path_scale", "scaled", "on", "cool3", 2018]
        x.update(g_false=2, other_false=1, raw=105)
        y = data["path_scale", "scaled", "on", "cool3", 2020]
        y.update(early=3)
        out = c.historical(data, base, "path_scale")
        self.assertEqual(out["failures"], {"A_ok": [2018, 2020], "J_FA": [], "J_ok": [2020], "cap": [2018]})

    def test_reference_must_match_old_joint(self):
        annual, pairs, history, prev = cases()
        prev[0]["two"] = 1
        with self.assertRaisesRegex(ValueError, "reference changed"):
            c.verify(annual, pairs, history, prev)
