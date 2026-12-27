"""Deterministic tests on generated data only."""
import unittest
import math
import numpy as np

if __package__:
    from . import thresholds as th
else:
    import thresholds as th


class ThresholdTests(unittest.TestCase):
    def test_strict_minimum_and_order(self):
        mv = np.array([-49., -40., np.nextafter(-40., 0.), -12.])
        z = np.full((4,4), -15.)
        r = th.tasks(mv,z,auxiliary=True)
        np.testing.assert_array_equal(r["row"],[0,0,1,1,2,2,2,3,3,3])
        np.testing.assert_array_equal(r["k"],[-50,-60,-50,-60,-50,-40,-60,-50,-40,-60])
        np.testing.assert_array_equal(r["weight"],[.5]*4+[1./3]*6)
        np.testing.assert_array_equal(np.bincount(r["row"],r["weight"]),np.ones(4))
        single = th.tasks(mv,z,auxiliary=False)
        np.testing.assert_array_equal(single["k"],np.full(4,-50))
        np.testing.assert_array_equal(single["weight"],np.ones(4))

    def test_ties_first_crossing_and_stale(self):
        z = np.array([[-50.,-60.,-75.,-62.],[-45.,-50.,-60.,-80.],
                      [-39.,-39.,-40.,-51.],[-5.,-49.,-50.,-60.],[-5.,-4.,-3.,-2.]])
        r = th.tasks(np.full(5,-30.),z,auxiliary=True)
        np.testing.assert_array_equal(r["lag"].reshape(-1,3),
            [[-1,-1,0],[0,-1,1],[2,1,99],[1,0,2],[99,99,99]])
        np.testing.assert_array_equal(r["target"].reshape(-1,3),
            [[0.,0.,.25],[.25,0.,1.],[1.,1.,0.],[1.,.25,1.],[0.,0.,0.]])
        single = th.tasks(np.full(5,-30.),z,auxiliary=False)
        np.testing.assert_array_equal(single["target"],r["target"][r["k"]==-50])

    def test_independent_expansion_across_blocks(self):
        rng = np.random.default_rng(7268)
        m = rng.integers(-49,15,size=2241).astype(float)
        z = rng.integers(-70,4,size=(len(m),4)).astype(float)
        r = th.tasks(m,z,auxiliary=True)
        ref = []
        for i,v in enumerate(m):
            levels = [k for k in (-50,-40,-60) if v>k]
            for k in levels:
                u = next((val for value,val in zip(z[i],(0.,.25,1.,1.)) if value<=k),0.)
                ref.append((i,k,u,1./len(levels)))
        self.assertGreater(len(ref),4096)
        np.testing.assert_array_equal(np.column_stack([r[f] for f in ("row","k","target","weight")]),ref)
        X = rng.normal(size=(len(m),49))
        a = th.design(X,m,masked=False,row=r["row"],k=r["k"])
        np.testing.assert_array_equal(a[:,6],X[r["row"],6])
        np.testing.assert_array_equal(a[r["k"]==-50],th.design(X,m,masked=False))

    def test_slots_no_mutation_and_mask(self):
        x = np.arange(1.,99.).reshape(2,49)
        old = x.copy()
        for masked in (False,True):
            b = th.design(x,[-12.,-17.],masked=masked)
            self.assertEqual(b.shape,(2,51))
            self.assertTrue(b.flags.c_contiguous)
            for i in range(49):
                zero = i in (0,1,2,3,7) or (masked and (25<=i<=34 or 39<=i<=42))
                np.testing.assert_array_equal(b[:,i],np.zeros(2) if zero else x[:,i])
        np.testing.assert_array_equal(x,old)

    def test_distance_only_no_level_or_upper_log_cap(self):
        X = np.ones((5,49))
        a = th.design(X,[-60.,-50.,-40.,-30.,200.],masked=True,
                      row=np.arange(5),k=np.array([-50,-50,-50,-40,-50]))
        np.testing.assert_array_equal(a[2],a[3])
        np.testing.assert_array_equal(a[:,49],[0.,0.,.5,.5,8.])
        np.testing.assert_allclose(a[:,50],[0.,0.,math.log(2.),math.log(2.),math.log(26.)])
        self.assertEqual(a.shape[1],51)

    def test_future_labels_cannot_change_design(self):
        mv = np.array([-30.,-49.,-12.])
        x = np.ones((3,49))
        for multi in (False,True):
            a = th.tasks(mv,np.zeros((3,4)),auxiliary=multi)
            b = th.tasks(mv,np.tile([0.,-80.,-80.,-80.],(3,1)),auxiliary=multi)
            self.assertFalse(np.array_equal(a["target"],b["target"]))
            for key in ("row","k","weight"):
                np.testing.assert_array_equal(a[key],b[key])
            base = th.design(x,mv,masked=False)
            x[2] += 1.
            np.testing.assert_array_equal(th.design(x,mv,masked=False)[:2],base[:2])

    def test_reject_invalid_hours_and_keys(self):
        for m,z in (([-50.],np.zeros((1,4))),([-10.],np.ones((1,3))),
                    ([-20.],[[0.,1.,2.,np.nan]]),([],np.empty((0,4)))):
            with self.assertRaises(ValueError):
                th.tasks(m,z,auxiliary=True)
        for kwargs in (dict(row=[0]),dict(row=[-1],k=[-50]),dict(row=[0],k=[-30])):
            with self.assertRaises(ValueError):
                th.design(np.ones((1,49)),[-40.],masked=True,**kwargs)
        with self.assertRaises(ValueError):
            th.design(np.ones((1,43)),[-40.],masked=True)


if __name__ == "__main__":
    unittest.main()
