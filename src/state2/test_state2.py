"""Small deterministic boundary, alignment, contrast and resampling tests."""
import unittest
import state2 as s

np = s.np


class Tests(unittest.TestCase):
    def test_trailing_window(self):
        # Event exactly at the cutoff. A second crossing after only 23 quiet hours is not new.
        dst = np.zeros(110)
        dst[[24,48,73]] = -50
        ready,events = s.history(dst)
        np.testing.assert_array_equal(events,[24,73])
        self.assertFalse(ready[:23].any())
        self.assertTrue(ready[23] and ready[72])
        self.assertFalse(ready[24:72].any())
        for k in (23,24,47,72):
            alt = dst.copy()
            alt[k+1:] = -99
            np.testing.assert_array_equal(s.history(alt)[0][:k+1],ready[:k+1])

    def test_alignment(self):
        ix = np.arange(9,15)
        masks = s.groups(ix,np.array([True,False,True,True,False,False]),[13])
        self.assertEqual([int(masks[k].sum()) for k in ("A","B","C","all",*s.H)],
                         [9,3,6,18,1,1,0,1])
        self.assertTrue(masks["H2"][2,1] and masks["H1"][3,0])

    def test_residual_sign_population(self):
        result = s.moments(np.array([[-2.,-6.],[-4.,-4.]]))
        self.assertEqual(result["delta_me"],-2.)
        self.assertEqual(result["dynamic_variance"],1.)
        self.assertEqual(result["delta_me2"],16.)
        self.assertEqual(result["delta_mse"],16.)

    def test_block_resample(self):
        # Repeating calendar blocks weights their individual channels, not their means.
        ids = [[0,1,2],[0,0,1],[1,1,0],[2,2,2]]
        w = np.array([np.bincount(row,minlength=3) for row in ids],float)
        b = np.array([0,1,1,1])
        diff = np.array([4.,0.,2.,-1.])
        point,lo,hi,n = s.paired_me(diff,b,w)
        self.assertEqual(n,2)
        direct = [np.concatenate([diff[b==j] for j in row]).mean() for row in ids[:-1]]
        np.testing.assert_allclose([point,lo,hi],[direct[0],*np.percentile(direct[1:],[2.5,97.5])])

    def test_gain_and_mean3(self):
        block = np.array([0,0,1,2])
        rows = [[0,1,2],[1,0,0],[2,2,2]]
        w = np.array([np.bincount(row,minlength=3) for row in rows],float)
        full_n = np.array([4.,5.,3.])
        loss = (np.arange(48).reshape(4,3,4)+1.)**2
        mask = np.ones((4,3),bool)
        mask[-1] = False
        n,rmse,pooled,g,_ = s.calculate(loss,mask,block,w,full_n,"mean3")
        for i,ids in enumerate(([0,1,2],[2,0,1,0,1])):
            v = loss[ids]
            np.testing.assert_allclose(rmse[i],np.sqrt(v.mean(0)).mean(0))
            np.testing.assert_allclose(pooled[i],np.sqrt(v.mean((0,1))))
            np.testing.assert_allclose(g[i],(v[:,:,:3]-v[:,:,3:]).sum((0,1))/(3*full_n[i]))
        self.assertEqual(n[2].sum(),0)
        self.assertTrue(np.isnan(rmse[2]).all())
        self.assertEqual(s.summaries(rmse[:,3]-rmse[:,0])[3],1)


if __name__=="__main__":
    unittest.main()
