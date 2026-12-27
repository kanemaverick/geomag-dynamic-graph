"""Synthetic consistency tests, with no observed events or fitted parameters."""
import unittest
from itertools import product

from conditional_alert import check_r09 as c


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
    flow = [dict(arm=b, year=y, no_opportunity=0, not_triggered=1, blocked=1,
                 early=2, opportunity=4, fire=3, k=5)
            for b, y in product(("A", "Q", "F"), c.YEARS)]
    groups = []
    for b, u, y in product(c.BINS, c.RULES, c.YEARS):
        early, late = int(b == "both"), int(b == "neither")
        groups.append(dict(group=b, rule=u, year=y, events=2*(early+late),
                           missed=late, zero=late, one=early, two=early))
    ov = [dict(zip(c.PKEY, k), common_raw=5, common_issued=4, common_false=1) for k in p]
    old = [[dict(route=r, arm=b, rule=u, year=y, **x) for u, y in product(c.RULES, c.YEARS)]
           for r, b in (("station_context", "additive"), ("sectors", "Q"))]
    return years, pairs, flow, groups, ov, list(c.intervals(a, p, h)), hist, *old


class TestForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = mock()

    def test_full_schema(self):
        self.assertEqual(len(c.verify(*self.rows)[0]), 252)
        self.assertEqual(sum(map(len, self.rows[:6])), 873)

    def test_mutations(self):
        for i, key in enumerate(("hits", "nmm", "blocked", "one", "common_issued", "early_lo")):
            with self.subTest(field=key):
                rows = list(self.rows)
                rows[i] = [dict(z) for z in rows[i]]
                rows[i][0][key] += 3
                with self.assertRaises((ValueError, AssertionError)):
                    c.verify(*rows)

    def test_one_year_is_not_enough(self):
        a, _, _, _, h, _ = c.verify(*self.rows)
        k = c.HPAIRS[1]
        a["fusion", "F", "cool3", 2015]["early"] += 1
        self.assertFalse(c.historical(a, h, k)["favorable"])
        a["fusion", "F", "cool3", 2016]["early"] += 1
        self.assertTrue(c.historical(a, h, k)["favorable"])
        a["fusion", "F", "cool3", 2017]["false"] += 1
        self.assertFalse(c.historical(a, h, k)["favorable"])


if __name__ == "__main__":
    unittest.main()
