"""Read-only boundary and independent arithmetic tests, no weights or observations needed."""
import unittest
from verify import (np,OUT,rows,unpack,region_flags,measure,paired,REGIONS,ARMS,CONTRASTS,
                    SEED,DRAWS)


class ReadoutTests(unittest.TestCase):
    def test_inclusive_mlat_and_mlt(self):
        a,n = region_flags(np.array([65.,-75.,64.99,75.01,-65.]),
                           np.array([18.,6.,6.01,17.99,0.]))
        np.testing.assert_array_equal(a,[True,True,False,False,True])
        np.testing.assert_array_equal(n,[True,True,False,False,True])

    def test_mean_before_restriction_and_time_specific_night(self):
        valid = np.array([[[[1,1,1],[1,1,0],[1,1,1]]]*2],bool)
        x = np.zeros(valid.shape)
        seeds = np.array([[.6,.2,.2],[.1,.2,.7],[.3,.4,.3]])
        x[:,:,0] = seeds.mean(0)
        x[:,:,1] = [.6,.4,0]
        x[:,:,2] = [.2,.5,.3]
        aur = np.zeros_like(valid)
        aur[...,0] = True
        night = aur.copy()
        night[:,:,2] = [False,True,False]
        keep,res = measure(x,valid,aur,night)
        self.assertTrue(keep.all())
        total,count,w,u,d = res["common",REGIONS[1]]
        self.assertTrue((total==2).all())
        self.assertAlmostEqual(w[0,0,0],1./1.8)
        self.assertNotAlmostEqual(w[0,0,0],(seeds[:,0]/seeds[:,:2].sum(1)).mean())
        self.assertAlmostEqual(u[0,0,0],.5)
        self.assertAlmostEqual(d[0,0,1],.1)
        self.assertEqual(count[0,0,2],0)
        self.assertEqual(d[0,0,2],0.)

    def test_empty_intersection_drops_whole_common_pair(self):
        valid = np.ones((2,2,3,2),bool)
        valid[0,1,0] = [True,False]
        valid[0,1,1] = [False,True]
        x = valid/valid.sum(-1,keepdims=True)
        keep,out = measure(x,valid,np.ones_like(valid),np.ones_like(valid))
        np.testing.assert_array_equal(keep,[False,True])
        self.assertTrue(np.isnan(out["common",REGIONS[0]][-1][0,1]).all())
        self.assertTrue(np.isfinite(out["available",REGIONS[0]][-1]).all())

    def test_event_resampling(self):
        excess = np.random.default_rng(37).normal(size=(7,2,3))
        idx = np.random.default_rng(SEED).choice(7,(DRAWS,7),replace=True)
        for (a,b),(name,p,lo,hi) in zip(CONTRASTS,paired(excess)):
            self.assertEqual(name,ARMS[a]+"_minus_"+ARMS[b])
            d = (excess[...,a]-excess[...,b])*100
            sims = d[idx].mean(axis=(1,2))
            np.testing.assert_allclose([p,lo,hi],[d.mean(),*np.quantile(sims,[.025,.975])],atol=1e-10)

    def test_archive_and_direct_primary_contrasts(self):
        ids,x,valid,aur,_ = unpack(list(rows(OUT/"readout.csv.gz")))
        self.assertEqual(len(ids),49)
        self.assertEqual(valid.size,19992)
        self.assertTrue(valid.all(2).any(-1).all())
        effects = list(rows(OUT/"effect.csv"))
        self.assertEqual(len(effects),18)
        # Compute per-event means directly, with no call to measure(), tables() or paired().
        for basis in ("available","common"):
            d = np.zeros((49,3))
            for i in range(49):
                for h in (0,1):
                    for a in range(3):
                        k = i,h,a
                        mask = valid[k] if basis=="available" else valid[i,h].all(0)
                        w = x[k][mask]
                        region = aur[k][mask]
                        if basis=="common":
                            w = w.astype(float)/sum(map(float,w))
                        d[i,a] += 50*(float(w[region].sum())-float(region.mean()))
            draws = np.random.default_rng(SEED).choice(49,(DRAWS,49),replace=True)
            for a,b in CONTRASTS:
                r, = [r for r in effects if r["region"]==REGIONS[0] and r["basis"]==basis
                      and r["contrast"]==ARMS[a]+"_minus_"+ARMS[b]]
                delta = d[:,a]-d[:,b]
                expected = [delta.mean(),*np.quantile(delta[draws].mean(1),[.025,.975])]
                observed = [float(r[k]) for k in ("estimate_pp","ci95_lo_pp","ci95_hi_pp")]
                np.testing.assert_allclose(observed,expected,rtol=0,atol=1e-10)


if __name__=="__main__":
    unittest.main()
