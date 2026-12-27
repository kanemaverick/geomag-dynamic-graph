"""Synthetic consistency tests, with no observed events or fitted parameters."""
import unittest
from itertools import product

from conditional_alert import check_r10 as c


def mock():
    # One miss and one event for each lead time, plus one empty alert.
    x = dict(n_events=4, n_eligible=123, raw=5, raw_bad=2, issued=4,
             early=2, two=1, hits=3, missed=1, false=1, g_false=0, other_false=1)
    h = {(b, u, y): x.copy() for b, u, y in product(("A", "J"), c.RULES, c.YEARS)}
    arms = [(r, b) for r in c.ARMS for b in c.ARMS[r]]
    a = {(*k, u, y): x.copy() for k, u, y in product(arms, c.RULES, c.YEARS)}
    p = {(*k, u, y): {f: int(f[1] == f[2]) for f in c.CELLS}
         for k, u, y in product(c.PAIRS, c.RULES, c.YEARS)}
    years = [dict(zip(c.KEY, k), **z) for k, z in a.items()]
    pairs = [dict(zip(c.PKEY, k), **z) for k, z in p.items()]
    hist = [dict(model=b, rule=u, year=y, n=4, **z) for (b, u, y), z in h.items()]
    budgets = [dict(route=r, arm=b, year=y, **dict(zip(c.BCOUNT, (
        5, 4, 1, *c.caps(b, (5, 4, 1)), 5, 4, 1, 5, 4, 1))))
               for (r, b), y in product(arms, c.YEARS)]
    rank = [dict(arm=b, year=y, tied=2, selected_tied=1, issued=16, early=2, two=1, hits=3, false=13)
            for b, y in product(c.RANKED, c.YEARS)]
    bins = [dict(arm=b, year=y, **{k: int(k == "short") for k in c.BINS})
            for b, y in product(c.DIAG, c.YEARS)]
    drift = [dict(arm=b, ref=q, year=y, **{k: int(k == "same_short") for k in c.PARTS})
             for (_, b, _, q), y in product(c.FOCUS, c.YEARS)]
    ov = [dict(zip(c.PKEY, k), common_raw=5, common_issued=4, common_false=1) for k in p]
    old = [[dict(route=r, arm=b, rule=u, year=y, **x) for u, y in product(c.RULES, c.YEARS)]
           for r, b in (("station_context", "additive"), ("sectors", "Q"), ("fusion", "F"))]
    return years, pairs, ov, budgets, rank, bins, drift, list(c.intervals(a, p, h)), hist, *old


class TestBudgets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = mock()

    def test_full_schema(self):
        self.assertEqual(len(c.verify(*self.rows)[0]), 308)
        self.assertEqual(sum(map(len, self.rows[:8])), 1254)

    def test_mutations(self):
        for i, key in enumerate(("hits", "nmm", "common_issued", "cap_raw", "issued",
                                 "next3_6", "same_short", "early_lo")):
            with self.subTest(field=key):
                rows = list(self.rows)
                rows[i] = [dict(z) for z in rows[i]]
                rows[i][0][key] += 3
                with self.assertRaises((ValueError, AssertionError)):
                    c.verify(*rows)

    def test_one_year_is_not_enough(self):
        a, _, _, _, h, *_ = c.verify(*self.rows)
        k = c.HPAIRS[1]
        a["fusion", "P", "cool3", 2015]["early"] += 1
        self.assertFalse(c.historical(a, h, k)["favorable"])
        a["fusion", "P", "cool3", 2016]["early"] += 1
        self.assertTrue(c.historical(a, h, k)["favorable"])
        a["fusion", "P", "cool3", 2017]["false"] += 1
        self.assertFalse(c.historical(a, h, k)["favorable"])


    def test_stricter_rule(self):
        a, p, _, _, h, *_ = c.verify(*self.rows)
        k = c.PAIRS[1]
        for y in c.YEARS:
            a["fusion", "P", "cool3", y].update(early=3, issued=5)
        z = c.result(a, p, h, k)
        self.assertTrue(z["favorable"])
        self.assertFalse(z["pass_r10"])
        for y in c.YEARS:
            a["fusion", "P", "cool3", y].update(early=2, issued=3, false=0)
        z = c.result(a, p, h, k)
        self.assertFalse(z["pass_r10"])
        self.assertTrue(z["retain_f"])
        self.assertFalse(c.result(a, p, h, k, "merge24_same_raw")["retain_f"])


if __name__ == "__main__":
    unittest.main()
