"""Small artificial examples for the annual station-arrival tables."""
import unittest
from itertools import product

from conditional_alert import check_r06 as c


def mock():
    yrows, prows, mrows, hrows = [], [], [], []
    ids = [(r, b) for r in c.ARMS for b in c.ARMS[r]]
    v = dict(n_events=4, n_eligible=100, raw=12, raw_bad=5, issued=7, early=2, two=1,
             hits=3, missed=1, false=4, g_false=1, other_false=3)
    for (r, b), y in product(ids, c.YEARS):
        for u in c.RULES:
            yrows.append(dict(route=r, arm=b, rule=u, year=y, **v))
        for j in c.horizons(r, b):
            mrows.append(dict(route=r, arm=b, year=y, horizon=j, n=100, sae=3., sse=1.))
    for k, u, y in product(c.PAIRS, c.RULES, c.YEARS):
        prows.append({**dict(zip(c.PKEY, (*k, u, y))), **{s: int(s[1] == s[2]) for s in c.CELLS}})
    for b, u, y in product(("A", "J"), c.RULES, c.YEARS):
        hrows.append(dict(model=b, rule=u, year=y, n=4, **v))
    return yrows, prows, mrows, hrows


class Audit(unittest.TestCase):
    def test_roundtrip(self):
        a, t, m, _ = c.verify(*mock())
        self.assertEqual((len(a), len(t), len(m)), (280, 350, 245))
        self.assertFalse(c.compare(a, t, c.PAIRS[0])["favorable"])
        self.assertAlmostEqual(c.pool(m, "continuous", "C", "-1")["RMSE"], .1)

    def test_swap(self):
        q = dict.fromkeys(c.CELLS, 0)
        q.update(nm2=3, n01=2, n2m=4, n10=1, n12=7)
        self.assertEqual(c.changes(q), dict(from_miss=3, from_zero=2, lost=5, both=10, paired=8))

    def test_wrong_margins(self):
        rows = mock()
        rows[1][0].update(nmm=0, nm1=1)
        with self.assertRaises(ValueError):
            c.verify(*rows)

    def test_wrong_error_support(self):
        rows = mock()
        rows[2][0]["n"] = 99
        with self.assertRaises(ValueError):
            c.verify(*rows)

    def test_duplicate_arm(self):
        rows = mock()
        for z in rows[0]:
            if z["route"] == "background" and z["arm"] == "S":
                z["raw"] += 1
        with self.assertRaises(ValueError):
            c.verify(*rows)

    def test_incomplete(self):
        rows = mock()
        rows[0].pop()
        with self.assertRaises(ValueError):
            c.verify(*rows)

    def test_false_alarm_noncompensation(self):
        a, t, _, _ = c.verify(*mock())
        pair = c.PAIRS[0]
        for y in c.YEARS:
            a[pair[0], pair[1], "cool3", y]["early"] += 1
        self.assertTrue(c.compare(a, t, pair)["favorable"])
        a[pair[0], pair[1], "cool3", 2016]["false"] += 1
        a[pair[0], pair[1], "cool3", 2017]["false"] -= 2
        out = c.compare(a, t, pair)
        self.assertFalse(out["favorable"])
        self.assertEqual(out["false_up"], [2016])
