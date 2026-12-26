"""Deterministic synthetic tests. All features and labels are generated in memory."""
import unittest
import numpy as np
from conditional_alert.r04 import joint_path as paths
from conditional_alert.r04.joint_path.features import W, M, S
from . import ARMS, design, expand_view, gate, slot_mask, fit_view, predict


class TestContext(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(16)
        self.x=rng.uniform(-2,2,(139,49))
        self.x[:3,14]=(-8.,0.,8.)
        self.d=rng.uniform(-48.,0.,139)
        self.y=rng.normal(-2.,14.,(139,4))
        self.noise=rng.normal(size=(139,14))

    def test_only_station_interactions_differ(self):
        before=self.x.copy()
        context=design(self.x,"context")
        additive=design(self.x,"additive")
        self.assertEqual(context.shape,(139,98))
        changed=np.flatnonzero((context!=additive).any(0))
        np.testing.assert_array_equal(changed,49+np.array(S))
        self.assertFalse(additive[:,changed].any())
        for arm in ARMS:
            bits=slot_mask(arm)
            expected={"context":98,"additive":84,"M":70,"W":58,"N42":98}
            self.assertEqual(int(bits.sum()),expected[arm])
        np.testing.assert_array_equal(self.x,before)

    def test_same_visible_gate_no_future(self):
        x=self.x
        g=np.tanh(x[:,14]/2.)
        np.testing.assert_array_equal(gate(x),g)
        self.assertTrue(g[0]<0 and g[1]==0 and g[2]>0)
        for arm in ARMS:
            a=design(x,arm,self.noise if arm=="N42" else None)
            np.testing.assert_array_equal(a[:,:49][:,W],x[:,W])
            np.testing.assert_array_equal(a[:,49:][:,W],x[:,W]*g[:,None])
            if arm!="W":
                np.testing.assert_array_equal(a[:,49:][:,M],x[:,M]*g[:,None])
            self.assertFalse(a[1,49:].any())
            self.assertFalse(a[:,~slot_mask(arm)].any())
        z=x.copy()
        z[71:]=-7.
        np.testing.assert_array_equal(design(z,"context")[:71],design(x,"context")[:71])
        z[:71,S]=2.
        np.testing.assert_array_equal(gate(z)[:71],g[:71])

    def test_mask_and_single_pseudo_draw(self):
        hours=np.arange(61,200,dtype=np.int32)
        mask=np.ones((len(hours),14),bool)
        mask[:,3]=False
        mask[::5,12]=False
        raw=paths.pseudo_raw(2000,hours,mask)
        np.testing.assert_array_equal(np.isfinite(raw),mask)
        params=paths.fit_pseudo(raw[:90])
        noise=paths.transform_pseudo(raw,params)
        self.assertFalse(noise[:,3].any())
        z=design(self.x,"N42",noise)
        np.testing.assert_array_equal(z[:,S],noise)
        np.testing.assert_array_equal(z[:,49:][:,S],noise*gate(self.x)[:,None])
        for arm in ("W","M"):
            x=design(self.x,arm)
            self.assertFalse(x[:,S].any() or x[:,49:][:,S].any())
        z=design(self.x,"W")
        self.assertFalse(z[:,M].any() or z[:,49:][:,M].any())

    def test_reject_bad_inputs(self):
        for arm in ("joint","unknown"):
            with self.assertRaises(ValueError):
                design(self.x,arm)
        for arm,noise in (("N42",None),("context",self.noise),("N42",self.noise[:,1:])):
            with self.assertRaises(ValueError):
                design(self.x,arm,noise)
        for arm in ("M","W"):
            with self.assertRaises(ValueError):
                expand_view(self.x,arm)
        for x in (self.x[:,1:],self.x.astype(np.float32),self.x*np.nan):
            with self.assertRaises(ValueError):
                gate(x)

    def test_all_interactions_off(self):
        for arm in ARMS:
            view="S" if arm in ARMS[:2] else arm
            x=paths.view_x(self.x,view,self.noise if arm=="N42" else None)
            baseline=paths.fit(x,self.y)
            check=fit_view(x,self.y,arm,interactions=False)
            self.assertFalse(check.coef[49:].any())
            np.testing.assert_allclose(check.residual,baseline.residual,atol=1.e-10,rtol=0.)
            full=expand_view(x,arm,interactions=False)
            np.testing.assert_allclose(check.absolute_mean(full,self.d),
                              baseline.absolute_mean(x,self.d),atol=1.e-10,rtol=0.)

    def test_fit_and_first_hit(self):
        for arm in ("context","additive"):
            fit=fit_view(self.x,self.y,arm)
            bank=paths.EmpiricalPaths(fit.residual)
            e,mean,output=predict(fit,bank,self.x,self.d,arm)
            hits=mean[:,None,:]+fit.residual[None,:,:]<=-50.
            first=np.where(hits.any(2),hits.argmax(2),4)
            want=(first[:,:,None]==np.arange(5)).mean(1)
            np.testing.assert_array_equal(output.joint,want)
            np.testing.assert_array_equal(e,want[:,2]+want[:,3])
            self.assertTrue(np.all(output.pattern_counts.sum(1)==len(self.x)))

    def test_threshold_equality_and_dependence(self):
        mean=np.zeros((3,4))
        mean[1]=np.nextafter(-50.,0.)
        mean[2]=-50.
        r=np.array([[0.,0.,-50.,-50.],[-50.,0.,-50.,0.],[0.,0.,0.,0.],[0.,-50.,-50.,0.]])
        a=paths.EmpiricalPaths(r).forecast(mean,batch=1)
        b=paths.EmpiricalPaths(r,stride=3).forecast(mean,batch=3)
        np.testing.assert_array_equal(paths.early(a.joint),[.25,.25,0.])
        np.testing.assert_array_equal(a.pattern_counts,b.pattern_counts)
        self.assertEqual(a.joint[2,0],1.)

    def test_block_boundary_and_fixed_gate(self):
        x=np.tile(self.x,(31,1))
        z=design(x,"context")
        np.testing.assert_array_equal(z[:,49:],x*np.tanh(x[:,14:15]/2.))
        x[:,14]=0.
        np.testing.assert_array_equal(design(x,"context"),design(x,"additive"))

    def test_same_year_path_origin(self):
        n=200
        t=np.arange(61,n-2,dtype=np.int32)
        d=np.linspace(-45.,0.,n)
        ok=np.ones(len(t),bool)
        ok[20]=False
        idx,y=paths.training_paths(t,ok,t+4<n,d[t-2],d[t-1],n)
        self.assertEqual(t[idx[-1]],n-6)
        self.assertNotIn(20,idx)
        np.testing.assert_array_equal(y,d[t[idx,None]+[-1,0,1,2]]-d[t[idx,None]-2])
        with self.assertRaises(ValueError):
            paths.training_paths(t,ok,t+4<n,d[t-2],d[t],n)


if __name__=="__main__":
    unittest.main()
