"""Pure, deterministic checks. No external files or learned coefficients."""
import unittest
import numpy as np
if __package__:
    from .timing import audit_year, columns, components, pair_stats, split_pairs
else:
    from timing import audit_year, columns, components, pair_stats, split_pairs


def fixture():
    # 84 and 234 fail the calendar boundary. 96 and 144 are exactly 24 hours from 120.
    t=np.array([84,85,86,87,88,96,118,119,120,144,145,233,234])
    e=np.array([120])
    lead=np.full(len(t),99,dtype=int)
    lead[6:9]=[2,1,0]
    X=np.zeros((len(t),8))
    X[:,0]=[5,4,6,6,4,5,5,5,3,5,3,2,5]
    a=np.repeat(np.array([6,7],dtype=np.int64),4)
    b=np.tile(np.array([8,1,2,3],dtype=np.int64),2)
    w=np.tile([1.,1./3,1./3,1./3],2)
    k=np.tile(np.array([0,1,1,1],dtype=np.int8),2)
    return t,lead,e,260,X,(a,b,w,k)


class TimingTests(unittest.TestCase):
    def test_ties_and_reused_donors(self):
        t,l,e,n,X,r=fixture()
        z=audit_year(t,l,e,n,X,r)
        self.assertEqual((z["positive_hours"],z["admissible_non_events"]),(2,6))
        stats=pair_stats(r)
        self.assertEqual((stats["pairs"],stats["distinct_negatives"],stats["max_reuse"]),(8,4,2))
        self.assertAlmostEqual(stats["effective"],6.)
        self.assertAlmostEqual(stats["same_weight"],2.)
        self.assertAlmostEqual(stats["matched_weight"],2.)
        a,b,w,k=r
        audit_year(t,l,e,n,X,(a+100,b+100,w,k),100)
        with self.assertRaises(ValueError):
            audit_year(t,l,e,n,X,(a+100,b+100,w,k),99)

    def test_donors_on_excluded_boundaries_and_equal_distances(self):
        t,l,e,n,X,r=fixture()
        for bad in (0,4,5,9,12):
            q=tuple(x.copy() for x in r)
            q[1][1]=bad
            with self.assertRaises(ValueError):
                audit_year(t,l,e,n,X,q)
        q=tuple(x.copy() for x in r)
        q[2][0]=.5
        with self.assertRaises(ValueError):
            audit_year(t,l,e,n,X,q)

    def test_absent_hour_does_not_change_other_mass(self):
        t=np.array([86,87,118])
        l=np.array([99,99,2])
        X=np.zeros((3,8))
        r=(np.array([2,2],dtype=np.int64),np.array([0,1],dtype=np.int64),
           np.array([.5,.5]),np.array([1,1],dtype=np.int8))
        z=audit_year(t,l,np.array([120]),180,X,r)
        self.assertEqual(z["absent_same"],1)
        self.assertEqual(pair_stats(split_pairs(r,"T"))["effective"],0.)
        self.assertEqual(pair_stats(split_pairs(r,"N"))["weight"],1.)
        with self.assertRaises(ValueError):
            audit_year(t,l,np.array([70,120]),180,X,r)

    def test_shared_design_and_type_subsets(self):
        _,_,_,_,x,r=fixture()
        for a in ("F","X","T","N","M"):
            z=columns(x,a)
            self.assertTrue(z.flags.c_contiguous)
            np.testing.assert_array_equal(z,x[:,:5] if a=="F" else x)
        self.assertEqual(len(split_pairs(r,"T")[0]),2)
        self.assertEqual(len(split_pairs(r,"N")[0]),6)
        np.testing.assert_array_equal(split_pairs(r,"M")[3],r[3])

    def test_loss_terms_and_finite_difference(self):
        t,l,_,_,_,r=fixture()
        X=np.sin(np.arange(len(t)*8).reshape(len(t),8))
        y=np.where(l==0,.25,np.isin(l,[1,2]).astype(float))
        beta=np.linspace(-.2,.3,9)
        full,g=components(X,y,beta,r)
        base,bg=components(X,y,beta,None)
        self.assertEqual(g[0],bg[0])
        self.assertAlmostEqual(full["total"]-base["total"],full["same_loss"]+full["matched_loss"])
        h=1.e-5
        derivative=[(components(X,y,beta+u,r)[0]["total"]-components(X,y,beta-u,r)[0]["total"])/(2*h)
                    for u in np.eye(9)*h]
        np.testing.assert_allclose(g,derivative,rtol=1.e-7,atol=2.e-8)
        beta[0]+=3.
        alt,_=components(X,y,beta,r)
        self.assertEqual((full["same_loss"],full["matched_loss"]),(alt["same_loss"],alt["matched_loss"]))


if __name__=="__main__":
    unittest.main()
