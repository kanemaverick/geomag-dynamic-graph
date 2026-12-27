"""Synthetic cases for locked annual ledgers, rank margins and matched changes."""
import unittest
from itertools import product
from conditional_alert import check_r08 as c


def mock():
    yrows, prows, flows, diag, hist, old = [], [], [], [], [], []
    ids = [(r, b) for r in c.ARMS for b in c.ARMS[r]]
    v = dict(n_events=4, n_eligible=8700, raw=12, raw_bad=5, issued=7, early=2, two=1,
             hits=3, missed=1, false=4, g_false=1, other_false=3)
    for (r, b), u, y in product(ids, c.RULES, c.YEARS):
        yrows.append(dict(route=r, arm=b, rule=u, year=y, **v))
    for k, u, y in product(c.PAIRS, c.RULES, c.YEARS):
        prows.append({**dict(zip(c.PKEY, (*k, u, y))), **{s: int(s[1] == s[2]) for s in c.CELLS}})
    for b, u, y in product(("A", "J"), c.RULES, c.YEARS):
        hist.append(dict(model=b, rule=u, year=y, n=4, **v))
    for b, u, y in product(("C", "B"), c.RULES, c.YEARS):
        old.append(dict(route="bounded", arm=b, rule=u, year=y, **v))
    for b, y in product(("C", "P", "Q"), c.YEARS):
        flows.append(dict(arm=b, year=y, opportunity=4, fire=3, blocked=1, early=2, k=12))
    for (b, r), y in product((("Q", "P"), ("Q", "C")), c.YEARS):
        z = dict.fromkeys(c.DIAG, 0)
        z.update(arm=b, ref=r, year=y, both_opportunity=4, rank_same=4, inside=3, outside=1)
        diag.append(z)
    cont = [dict(route="continuous", arm="C", rule=u, year=y, **v)
            for u, y in product(c.RULES, c.YEARS)]
    return yrows, prows, flows, diag, hist, old, cont


class Audit(unittest.TestCase):
    def test_roundtrip(self):
        a, t, f, d, _ = c.verify(*mock())
        self.assertEqual((len(a), len(t), len(f), len(d)), (280, 266, 21, 14))
        self.assertFalse(any(c.compare(a, t, k)["favorable"] for k in c.PRIMARY))
        self.assertEqual(len(c.DUPLICATES), 1)

    def rejected(self, table, column, value):
        inputs = mock()
        inputs[table][0][column] = value
        with self.assertRaises(ValueError):
            c.verify(*inputs)

    def test_earlier_identity(self):
        self.rejected(5, "raw", 13)
        self.rejected(6, "raw", 13)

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
            a["sectors", "Q", "cool3", y]["early"] += 1
        self.assertTrue(c.compare(a, t, k)["favorable"])
        a["sectors", "Q", "cool3", c.YEARS[-1]]["false"] += 1
        self.assertFalse(c.compare(a, t, k)["favorable"])


def groups():
    rows = []
    for ref, u, g, y in product(("P", "C"), c.RULES, c.GROUPS, c.YEARS):
        count = int(g == "sync")
        unit = 2 * count
        rows.append(dict(arm="Q", ref=ref, rule=u, group=g, year=y, events=4 * count,
                         q_early=unit, ref_early=unit, kept=unit, gained=0, lost=0,
                         eligible=8700 * count if g != "no_chance" else "NA",
                         q_false=4 * count if g != "no_chance" else "NA",
                         ref_false=4 * count if g != "no_chance" else "NA"))
    return rows


def metrics():
    return [dict(arm=k, horizon=h, year=y, n=8062 + int(y == c.YEARS[0]), sae=40., sse=25.)
            for k, h, y in product(c.ARMS["residual"], c.HORIZONS, c.YEARS)]


class Conditionals(unittest.TestCase):
    def setUp(self):
        self.a, self.p, self.flow, _, _ = c.verify(*mock())

    def test_denominators(self):
        self.assertEqual(len(c.verify_groups(groups(), self.a, self.p, self.flow)), 112)
        m = c.verify_errors(metrics(), self.a)
        self.assertEqual(len(m), 140)
        self.assertEqual(c.pooled(m, "Q", "net3")[:2], (56435, 280. / 56435))

    def test_undefined_hours(self):
        x = groups()
        next(z for z in x if z["group"] == "no_chance")["eligible"] = 0
        with self.assertRaises(ValueError):
            c.verify_groups(x, self.a, self.p, self.flow)

    def test_false_hour_regrouping(self):
        x = groups()
        x[0]["q_false"] -= 1
        x[7]["q_false"] += 1
        x[0]["eligible"] -= 1
        x[7]["eligible"] += 1
        with self.assertRaises(ValueError):
            c.verify_groups(x, self.a, self.p, self.flow)

    def test_nonfinite_or_wrong_sample(self):
        for key, value in [("n", 8061), ("sae", float("inf")), ("sse", 0.)]:
            x = metrics()
            x[0][key] = value
            with self.assertRaises(ValueError):
                c.verify_errors(x, self.a)

    def test_net_bounds(self):
        x = metrics()
        next(z for z in x if z["horizon"] == "net3")["sse"] = 125.
        with self.assertRaises(ValueError):
            c.verify_errors(x, self.a)


if __name__ == "__main__":
    unittest.main()
