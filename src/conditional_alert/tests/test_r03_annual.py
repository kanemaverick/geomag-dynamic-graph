"""Synthetic checks of paired differences, absent subgroups and invariant baselines."""
from unittest import TestCase
from conditional_alert import check_r03 as c


def constructed():
    hist = [dict(year=y, n=10, n_eligible=100, rule="cool3", model="J") for y in c.YEARS]
    example = dict(n_events=10, n_eligible=100, raw=15, raw_bad=7, issued=8, hits=6, missed=4,
                   early=4, two=2, false=2, g_false=1, other_false=1)
    rows = [dict(example, route=r, arm=a, view=v, rule=m, year=y) for r, a, v, m, y in c.grid()]
    return rows, hist


class AnnualTests(TestCase):
    def test_grid_and_pair(self):
        rows, hist = constructed()
        self.assertEqual(len(c.verify(rows, hist)), 364)
        rows[0].update(early=5, false=3, issued=9, g_false=2)
        d = c.contrast(c.verify(rows, hist), "response")
        self.assertEqual(d["delta"], (1, 0, 1))
        self.assertEqual(d["false_up"], [2015])
        self.assertEqual(d["min_without_one"], 0)

    def test_group_integrity(self):
        rows, hist = constructed()
        rows[0].update(g_false="NA", other_false="NA")
        self.assertEqual(len(c.verify(rows, hist)), 364)
        for v in ("NA", 0):
            rows[0].update(g_false=v, other_false=1)
            with self.assertRaises(ValueError):
                c.verify(rows, hist)

    def test_drift_in_year_view_or_trigger_count(self):
        rows, hist = constructed()
        with self.assertRaises(ValueError):
            c.verify(rows[:-1] + rows[:1], hist)
        with self.assertRaises(ValueError):
            c.verify([dict(rows[0], raw=14)] + rows[1:], hist)
        row = next(x for x in rows if x["route"] == "fallback" and x["arm"] == "wind" and x["view"] == "late1")
        row.update(early=3)
        with self.assertRaises(ValueError):
            c.verify(rows, hist)
