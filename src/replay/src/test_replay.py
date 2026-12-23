"""Synthetic checks independent of archived observations."""
import unittest
import numpy as np
from scores import combine, RECENT, REFERENCE, T, LEGAL
from performance import match_future, predict, ordered, precision_stats, B, CAL_BLOCK


class ReplayChecks(unittest.TestCase):
    def test_strict_target_edges(self):
        y,lead,idx=match_future(np.array([4,5,19,20,21]),np.array([20,200]))
        np.testing.assert_array_equal(y,[0,1,1,0,0])
        np.testing.assert_array_equal(lead,[-1,15,1,-1,-1])
        np.testing.assert_array_equal(idx,[-1,0,0,-1,-1])

    def test_three_ticks_per_event(self):
        for event in range(200,205):
            y,lead,_=match_future(T,np.array([event]))
            self.assertEqual(y.sum(),3)
            self.assertTrue((lead[y==1]>0).all() and (lead[y==1]<=15).all())

    def test_year_frame(self):
        self.assertEqual(T[LEGAL][0],115)
        self.assertEqual(T[LEGAL][-1]+20,525600)
        self.assertEqual(B,53)
        self.assertEqual((CAL_BLOCK==52).sum(),288)

    def test_eligibility(self):
        n=np.full((100,2,3),10)
        den=np.full_like(n,20)
        edge=np.zeros_like(n)
        n[:,1]=0
        edge[50+RECENT,0,2]=8
        edge[50+REFERENCE,0,1]=4
        x=np.arange(len(n),dtype=float)
        _,s,a=combine(den,edge,n,x)
        self.assertAlmostEqual(s[50],.6)
        self.assertEqual(a[50],49)
        n[51:,0,1]=0
        n[46,0,1]=0
        self.assertAlmostEqual(combine(den,edge,n,x)[1][50],.6)
        n[44,0,1]=9
        self.assertTrue(np.isnan(combine(den,edge,n,x)[1][50]))

    def test_tied_groups_and_weights(self):
        x=np.array([4,4,3,2])
        y=np.array([0,1,1,0])
        ranked=ordered(y,x,np.array([0,0,1,1]))
        r=precision_stats(ranked,np.ones(2,dtype=int))
        np.testing.assert_allclose(r,[(.5+2/3)/2,.5,.625])
        np.testing.assert_allclose(precision_stats(ranked,np.array([0,2])),[1,.5,1])
        tied=ordered(y,x*0,np.zeros(4,int))
        np.testing.assert_allclose(precision_stats(tied,np.ones(1,dtype=int)),[.5,.5,.5])

    def test_issue_threshold_and_cooldown(self):
        t=np.arange(0,45,5)
        score=np.ones(9)
        eligible=np.ones(9,bool)
        eligible[4]=False
        self.assertEqual(predict(t,score,eligible,t>=5,1.),[1,5,8])


if __name__=="__main__":
    unittest.main()
