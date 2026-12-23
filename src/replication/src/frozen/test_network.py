"""Synthetic boundary, masking, classification and resampling tests."""
import unittest
from network import np, metrics, pearson, groups, compute
from catalog import episodes, intersects, bounds, choose, LAG
from summary import bootstrap, density, contrasts


def direct(x):
    rs=[]
    for i,j in zip(*np.triu_indices(x.shape[1],1)):
        obs=x[:,[i,j]]
        common=obs[np.isfinite(obs).all(axis=1)]
        if len(common)<10 or (np.ptp(common,axis=0)==0).any():
            rs.append(np.nan)
        else:
            rs.append(np.corrcoef(common.T)[0,1])
    return np.array(rs)


class TestNetwork(unittest.TestCase):
    def test_exact_pair_support(self):
        rng=np.random.default_rng(428)
        x=rng.normal(size=(8,12,10))
        x[:,:2,0]=np.nan
        x[:,2:4,1]=np.nan
        x[:,:,2]=3.1
        x[:,2:,3]=17
        x[:,:,4]=x[:,:,1]
        x[:,:,5]=-x[:,:,1]
        x[:,:,9]=np.nan
        y=pearson(x)
        for a,b in zip(x,y):
            np.testing.assert_allclose(b,direct(a),atol=1e-11,rtol=0.)
        self.assertTrue(np.isnan(y[:,0]).all())  # 8 shared
        self.assertTrue(np.isnan(y[:,2]).all())  # 10 shared but constant on intersection

    def test_threshold_and_no_pairs(self):
        x=np.arange(12.,dtype=float)
        z=np.column_stack([x,-x,x,x*0])[None]
        day=np.zeros((1,4),bool)
        n,b,s,member=metrics(z,day)
        np.testing.assert_array_equal(n,[[3,0,3]])
        np.testing.assert_array_equal(b[0,0],[1,1,1])
        np.testing.assert_array_equal(s,[[3,0,3]])
        self.assertTrue(np.isnan(density(b,n)[0,1]).all())
        self.assertTrue(np.isnan(pearson(np.zeros((1,12,4)))).all())

    def test_last_completed_slot(self):
        for rem in range(5):
            t=1440+rem
            self.assertEqual(bounds(t),(1315,1520))
            for lag in LAG:
                end=(t+lag)//5
                self.assertTrue(t+lag-5 < end*5 <= t+lag)
                if lag>=70:
                    self.assertGreater((end-13)*5,t)

    def test_region_edges_and_fallback(self):
        mlt=np.array([[6,18,5.99,17.99,np.nan]])
        night,fallback=groups(np.array([1]),mlt,np.zeros(5))
        np.testing.assert_array_equal(night,[[False,True,True,False,True]])
        self.assertEqual(fallback.sum(),1)

    def test_no_future_data(self):
        x=np.random.default_rng(5).normal(size=(200,12))
        t=401
        mlt=np.zeros_like(x)
        p=np.array([[t,t+1]])
        a,_=compute(p,x,mlt,np.zeros(12))
        x[t//5:]=np.nan
        mlt[t//5:]=12
        b,_=compute(p,x,mlt,np.zeros(12))
        for k in a:
            np.testing.assert_array_equal(a[k][:,:,LAG<=0],b[k][:,:,LAG<=0])
        self.assertTrue((a["den"][:,:,LAG>=20]!=b["den"][:,:,LAG>=20]).any())

    def test_day_bootstrap(self):
        vals=np.array([[0.],[10.],[20.],[90.]])
        days=np.array([1,1,1,3])
        z=bootstrap(vals,days,nboot=200)
        np.testing.assert_allclose(z[:,0],[30,10,90])

    def test_did(self):
        x=np.ones((3,2,len(LAG),2,3))*.1
        x[:,0,LAG>=5,0]=.12
        x[:,1,LAG>=5,0]=.17
        x[:,0,LAG>=5,1]=.15
        result=contrasts(x)
        np.testing.assert_allclose(result[:,LAG>=5,0,:,3],-.05)
        np.testing.assert_allclose(result[:,LAG>=5,2,:,3],.10)

    def test_catalog_intervals(self):
        gaps,p2=episodes([0,90,91,121,151],[1,2,3,1,2],[False,False,True,False,False])
        self.assertTrue(intersects(p2,-90,90))
        self.assertFalse(intersects(p2,91,110))
        self.assertTrue(intersects(gaps,120,130))
        self.assertFalse(intersects(gaps,121,130))
        self.assertEqual(p2,[(90,91)])

    def test_control_spacing(self):
        # Rare first, then chronological order. Exactly 180 minutes is valid.
        self.assertEqual(choose({17:[1010,1180],16:[1000],18:[1011,1190]}),{16:1000,17:1180})


if __name__=="__main__":
    unittest.main()
