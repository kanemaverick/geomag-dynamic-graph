"""Check R02 table invariants on a small, entirely invented population."""
from itertools import product
from unittest import TestCase
from conditional_alert import check_r02 as c


def constructed():
    row = dict(n_eligible=50, raw=9, raw_bad=3, issued=6, early=3, two=1, hits=4,
               missed=1, false=2, g_false=1, other_false=1)
    history = [dict(row, year=y, rule=r, model=m, n=5)
               for y, r, m in product(c.YEARS, c.RULES, ("A", "J"))]
    table = [dict(row, n_events=5, **dict(zip(c.KEY, k))) for k in c.grid()]
    return table, history


class GridCheck(TestCase):
    def test_paired_omission_and_increased_false_count(self):
        rows, hist = constructed()
        for row in rows:
            if row["route"] == "windows" and row["arm"] == "S":
                if row["year"] == 2017:
                    row.update(early=4, issued=7, false=3, other_false=2)
                if row["year"] == 2019:
                    row.update(issued=5, false=1, other_false=0)
        data = c.verify(rows, hist)
        self.assertEqual(len(data), 420)
        d = c.contrast(data, "windows", "S", "M")
        self.assertEqual(d["delta"], (1, 0, 0))
        self.assertEqual(d["min_without_one"], 0)
        self.assertEqual(d["false_up"], [2017])

    def test_missing_repeated_or_misplaced_rows_fail(self):
        rows, hist = constructed()
        for bad in [rows[:-1], rows + rows[:1], rows[:-1] + [dict(rows[-1], year=2022)]]:
            with self.assertRaises(ValueError):
                c.verify(bad, hist)
        with self.assertRaises(ValueError):
            c.verify(rows, hist + hist[:1])

    def test_changed_raw_counts_denominator_and_reference_fail(self):
        rows, hist = constructed()
        for field in ("raw", "n_eligible", "false", "raw_bad"):
            with self.assertRaises(ValueError):
                c.verify([dict(rows[0], **{field: rows[0][field] + 1})] + rows[1:], hist)
        hist[0]["two"] = 2
        with self.assertRaises(ValueError):
            c.verify(rows, hist)
