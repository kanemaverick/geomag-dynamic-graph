"""Small deterministic boundary, ranking, and pooled resampling tests."""
import sys
sys.dont_write_bytecode = True
import unittest
import opportunity as op
from opportunity import np
import verify


class Tests(unittest.TestCase):
    def test_ready_uses_past_and_current(self):
        z = np.zeros(90)
        z[24] = -50
        idx = np.arange(23,86)
        ok,_ = op.qualify(z,idx)
        self.assertTrue(ok[0] and ok[25])
        self.assertFalse(ok[1:25].any())
        for i in [23,24,47,48]:
            changed = z.copy()
            changed[i+1:] = -100
            self.assertEqual(op.qualify(changed,np.array([i]))[0][0],ok[i-23])

    def test_h1_is_retained_not_relabeled(self):
        z = np.zeros(60)
        z[30:33] = [-50,-60,-55]
        ok,h = op.qualify(z,np.arange(26,31))
        np.testing.assert_array_equal(ok,[True,True,True,True,False])
        np.testing.assert_array_equal(h.any(1),[False,True,True,True])
        np.testing.assert_array_equal(h[:,1:].any(1),[False,True,True,False])

    def test_average_then_select_horizon(self):
        x = np.array([[-90.,-50.,-10.],[-90.,-10.,-50.],[-90.,-30.,-30.]])
        mean = x.mean(0,keepdims=True)
        self.assertEqual(op.scores(mean,2)[0],30)
        self.assertEqual(op.scores(mean,1)[0],90)
        self.assertNotEqual(op.scores(x,2).mean(),op.scores(mean,2)[0])

    def test_ties_move_together(self):
        scores = np.array([9.,9.,8.,7.,7.])
        y = np.array([True,False,False,False,True])
        for order in (np.arange(5),np.array([1,0,2,4,3])):
            ap,auc = op.measured(scores[order],y[order])
            self.assertAlmostEqual(ap,.5*.5+.5*.4)
            self.assertEqual(auc,.5)
        self.assertEqual(op.measured(np.zeros(5),y),(.4,.5))

    def test_weighted_ties_and_missing_draw(self):
        scores = np.array([6.,5.,4.,4.,3.,2.,1.,1.,0.])
        y = np.array([0,0,1,0,0,0,1,0,0],bool)
        block = np.array([1,1,0,1,0,1,2,1,0])
        w = np.array([[1,1,1],[0,3,0],[0,2,1],[2,0,1],[0,0,3]])
        a = op.resample(scores,y,block,w)
        meta,points = op.curve("S23","test",scores,y,block)
        _,pos,neg = verify.score_path(points,meta)
        self.assertLess(len(points),len(y))
        b = verify.weighted_paths(pos[:,:3],neg[:,:3],w)
        np.testing.assert_allclose(a,b,equal_nan=True)
        self.assertTrue(np.isnan(a[1]))
        for weight,value in zip(w,a):
            ix = np.repeat(np.arange(len(y)),weight[block])
            s,truth = scores[ix],y[ix]
            if truth.any():
                # AP equals mean precision at the score of each positive with all ties retained.
                brute = np.mean([truth[s>=level].mean() for level in s[truth]])
                self.assertAlmostEqual(value,brute)

    def test_calendar(self):
        self.assertEqual(np.bincount(op.IX//168).tolist(),[109]+[168]*103+[69])
        weights,_ = op.make_weights()
        self.assertEqual(weights.shape,(5000,105))
        self.assertTrue((weights.sum(axis=1)==105).all())


if __name__=="__main__":
    unittest.main(verbosity=2)
