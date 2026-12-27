"""Numerical checks with deterministic synthetic opportunities only."""
import math
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import event_loss as el
else:
    import event_loss as el


def reference(x, ids, beta, kind):
    """Independent scalar calculation on moderate logits, without the analytic kernel."""
    neg = []
    pos = {}
    for row, key in zip(x, ids, strict=True):
        z = beta[0] + math.fsum(u*v for u,v in zip(row,beta[1:],strict=True))
        p = 1. / (1. + math.exp(-z))
        if key < 0:
            neg.append(-math.log1p(-p))
        else:
            pos.setdefault(int(key), []).append(p)
    risk = math.fsum(neg) + 5. * math.fsum(v*v for v in beta[1:])
    for values in pos.values():
        if kind == "P":
            risk -= math.fsum(math.log(v) for v in values)/len(values)
        else:
            risk -= math.log1p(-math.prod(1.-v for v in values))
    return risk


def fixture():
    rng = np.random.default_rng(625)
    x = rng.standard_normal((53,6))
    ids = np.full(len(x), -1)
    ids[[0,9,16,19,21,32,33,49]] = [0,7,0,9,12,7,9,25]
    return x, ids, rng.normal(0., .3, x.shape[1]+1)


def finite_differences():
    x, ids, b = fixture()
    errors = {}
    h = 2.e-5
    for kind in ("P", "G"):
        value, g, hess = el.objective(x, ids, b, kind)
        ref = reference(x, ids, b, kind)
        dg, dh = [], []
        for v in np.eye(len(b))*h:
            dg.append((reference(x, ids, b+v, kind)-reference(x, ids, b-v, kind))/(2*h))
            dh.append((el.objective(x, ids, b+v, kind)[1]-el.objective(x, ids, b-v, kind)[1])/(2*h))
        errors[kind] = dict(value=abs(value-ref), gradient=float(np.max(np.abs(g-dg))),
                            hessian=float(np.max(np.abs(hess-np.array(dh).T))))
    return errors


class EventLossTests(unittest.TestCase):
    def test_independent_derivatives(self):
        for errors in finite_differences().values():
            self.assertLess(errors["value"], 1e-12)
            self.assertLess(errors["gradient"], 1e-7)
            self.assertLess(errors["hessian"], 1e-7)

    def test_single_chance_is_identical(self):
        x, ids, b = fixture()
        ids[ids>=0] = np.arange((ids>=0).sum())
        left, right = (el.objective(x, ids, b, kind) for kind in ("P","G"))
        for l, r in zip(left, right, strict=True):
            np.testing.assert_array_equal(l, r)
        m = el.fit_pair(x, ids)
        np.testing.assert_array_equal(m["P"]["coef"], m["G"]["coef"])
        self.assertEqual(m["G"]["steps"], 0)

    def test_equal_groups_and_hourly_negatives(self):
        x = np.zeros((5, 1))
        ids = np.array([4, 5, -1, 4, -1])
        b = np.zeros(2)
        p, gp, _ = el.objective(x, ids, b, "P")
        g, gg, _ = el.objective(x, ids, b, "G")
        self.assertAlmostEqual(p, 4*math.log(2.))
        self.assertAlmostEqual(g, 3*math.log(2.)-math.log(.75))
        self.assertAlmostEqual(gp[0], 0.)
        self.assertAlmostEqual(gg[0], 1.-.5-1./3.)
        doubled = np.r_[ids,-1]
        for kind, orig in (("P",p),("G",g)):
            loss, _, _ = el.objective(np.zeros((6,1)), doubled, b, kind)
            self.assertAlmostEqual(loss-orig, math.log(2.))

    def test_nonconvex_example_and_extremes(self):
        x = np.array([[-8.],[8.],[0.]])
        ids = np.array([11,11,-1])
        b = np.array([-8.,0.])
        self.assertLess(np.linalg.eigvalsh(el.objective(x, ids, b, "G")[2])[0],0.)
        for intercept in (-1000., 1000.):
            for kind in ("P","G"):
                vals = el.objective(x, ids, [intercept,0.], kind)
                self.assertTrue(all(np.isfinite(v).all() for v in vals))
            if intercept < 0:
                loss, g, _ = el.objective(x, ids, [intercept,0.], "G")
                self.assertAlmostEqual(loss, 1000.-math.log(2.))
                self.assertAlmostEqual(g[0], -1.)
        for kind in ("P","G"):
            result = el.objective(x, ids, [0.,125.], kind)
            self.assertTrue(all(np.isfinite(v).all() for v in result))

    def test_permutation_and_separate_calendars(self):
        x, ids, b = fixture()
        perm = np.arange(len(ids))[::-1]
        for kind in ("P","G"):
            a = el.objective(x, ids, b, kind)
            c = el.objective(x[perm], ids[perm], b, kind)
            for u, v in zip(a, c, strict=True):
                np.testing.assert_allclose(u, v, rtol=2e-14, atol=1e-12)
        # Reusing a local hour as the ID across years would collapse two events.
        a = el.objective(np.zeros((3,1)),[10070,20070,-1],[0.,0.],"P")[0]
        c = el.objective(np.zeros((3,1)),[70,70,-1],[0.,0.],"P")[0]
        self.assertAlmostEqual(a-c,math.log(2.))

    def test_fit_descent_warm_start_and_causality(self):
        x, ids, _ = fixture()
        first = el.fit_pair(x, ids)
        rerun = el.fit_pair(x, ids)
        warm = el.objective(x, ids, first["P"]["coef"], "G")[0]
        self.assertLessEqual(first["G"]["loss"], warm+1.e-12)
        self.assertAlmostEqual(first["G"]["trace"][0]["loss"], warm)
        for k,m in first.items():
            np.testing.assert_array_equal(m["coef"], rerun[k]["coef"])
            self.assertLessEqual(m["gradient_inf"],1.e-7)
            for row in m["trace"]:
                self.assertGreater(row["descent"],0.)
                self.assertLessEqual(row["next_loss"], row["loss"]+1.e-12)
            changed=x.copy()
            changed[20:]=900.
            np.testing.assert_array_equal(el.predict(m, x)[:20], el.predict(m, changed)[:20])
            self.assertTrue((el.predict(m,x)>0.).all())

    def test_fold_errors(self):
        x, ids, b = fixture()
        for bad in (np.full(len(ids),-1),np.arange(len(ids)),np.full(len(ids),-2),
                    np.where(ids<0,-1,1),ids.astype(float),ids[:-1]):
            with self.assertRaises(ValueError):
                el.fit_pair(x,bad)
        with self.assertRaises(ValueError):
            el.fit_pair(x[:0],ids[:0])
        with self.assertRaises(ValueError):
            el.objective(x,ids,b,"unexpected")
        with patch.object(el,"MAX_STEPS",0):
            with self.assertRaises(ArithmeticError):
                el.fit_pair(x,ids)
        with patch.object(el,"MAX_HALVINGS",-1):
            with self.assertRaises(ArithmeticError):
                el.fit_pair(x,ids)

    def test_group_across_compute_blocks(self):
        x = np.zeros((4100,2))
        ids = np.full(4100,-1)
        ids[4095:4097] = 4
        for kind in ("G","P"):
            b = np.array([-1.,.04,-.1])
            actual = el.objective(x,ids,b,kind)[0]
            self.assertAlmostEqual(actual, reference(x,ids,b,kind), places=10)


if __name__ == "__main__":
    unittest.main()
