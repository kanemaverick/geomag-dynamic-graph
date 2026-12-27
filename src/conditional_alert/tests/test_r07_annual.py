"""Synthetic cases for locked annual ledgers, rank margins and matched changes."""
import unittest
from itertools import product
from conditional_alert import check_r07 as c


def mock():
    yrows, prows, flows, diag, hist, old = [], [], [], [], [], []
    ids = [(r, b) for r in c.ARMS for b in c.ARMS[r]]
    v = dict(n_events=4, n_eligible=100, raw=12, raw_bad=5, issued=7, early=2, two=1,
             hits=3, missed=1, false=4, g_false=1, other_false=3)
    for (r, b), u, y in product(ids, c.RULES, c.YEARS):
        yrows.append(dict(route=r, arm=b, rule=u, year=y, **v))
    for k, u, y in product(c.PAIRS, c.RULES, c.YEARS):
        prows.append({**dict(zip(c.PKEY, (*k, u, y))), **{s: int(s[1] == s[2]) for s in c.CELLS}})
    for b, u, y in product(("A", "J"), c.RULES, c.YEARS):
        hist.append(dict(model=b, rule=u, year=y, n=4, **v))
    for b, u, y in product(("C", "S"), c.RULES, c.YEARS):
        old.append(dict(route="window", arm=b, rule=u, year=y, **v))
    for b, y in product(("C", "S", "B"), c.YEARS):
        flows.append(dict(arm=b, year=y, opportunity=4, fire=3, blocked=1, early=2, k=12))
    for (b, r), y in product((("S", "C"), ("B", "C"), ("B", "S")), c.YEARS):
        z = dict.fromkeys(c.DIAG, 0)
        z.update(arm=b, ref=r, year=y, both_opportunity=4, rank_same=4, inside=3, outside=1)
        diag.append(z)
    return yrows, prows, flows, diag, hist, old


class Audit(unittest.TestCase):
    def test_roundtrip(self):
        a, t, f, d, _ = c.verify(*mock())
        self.assertEqual((len(a), len(t), len(f), len(d)), (266, 266, 21, 21))
        self.assertFalse(any(c.compare(a, t, k)["favorable"] for k in c.PRIMARY))
        self.assertEqual(len(c.DUPLICATES), 4)

    def rejected(self, table, column, value):
        inputs = mock()
        inputs[table][0][column] = value
        with self.assertRaises(ValueError):
            c.verify(*inputs)

    def test_r06_identity(self):
        self.rejected(5, "raw", 13)

    def test_membership(self):
        self.rejected(1, "nm1", 1)
        self.rejected(1, "nmm", -1)

    def test_cooldown(self):
        self.rejected(2, "blocked", 2)
        self.rejected(2, "k", 11)

    def test_denominator(self):
        self.rejected(3, "no_opportunity", 1)

    def test_rank_margin(self):
        self.rejected(3, "sum_dk", 4)
        self.rejected(3, "sum_dm", 3)
        self.rejected(3, "rank_down", 1)

    def test_lost_and_gained(self):
        self.rejected(3, "lost_outside", 1)
        self.rejected(3, "gain_ref_blocked", 1)

    def test_one_unfavorable_year(self):
        a, t, _, _, _ = c.verify(*mock())
        k = c.PRIMARY[0]
        for y in c.YEARS:
            a["bounded", "B", "cool3", y]["early"] += 1
        self.assertTrue(c.compare(a, t, k)["favorable"])
        a["bounded", "B", "cool3", c.YEARS[-1]]["false"] += 1
        self.assertFalse(c.compare(a, t, k)["favorable"])


if __name__ == "__main__":
    unittest.main()
