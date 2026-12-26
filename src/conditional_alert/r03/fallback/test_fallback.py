"""Small deterministic tests. All arrays are generated in memory."""
import unittest
import numpy as np
from . import core as c


def synthetic(seed=11,n=284):
    rng=np.random.default_rng(seed)
    t=np.arange(61,n-2,dtype=np.int32)
    raw=rng.random((n,6))>.15
    raw[80:83,:5]=False
    raw[80:83,5]=True
    selected=np.arange(6)<5
    w=rng.normal(size=(len(t),7))
    response=rng.normal(size=(n,4))
    fake=rng.normal(size=(n,4))
    def make(valid,lag):
        h=t-1-lag
        counts=c.available_counts(valid,selected,h)
        q=counts.mean(axis=1,keepdims=True)/5.
        return dict(w=w.copy(),m=np.column_stack(((counts-4.)/2.,(counts-3.)/3.)),
                    counts=counts,q=q,s=response[h]*(q>0.),noise=fake[h]*(q>0.))
    views=make(raw,0),make(raw,1)
    outage=make(np.zeros_like(raw),0)
    rows=np.flatnonzero((t%17!=0)&(t+4<n))
    return t,raw,selected,dict(views=views,rows=rows,y=np.isin(t[rows]%31,[2,3])),outage


class TestFallback(unittest.TestCase):
    def setUp(self):
        self.t,self.raw,self.selected,self.block,self.gap=synthetic()
        self.blocks=[self.block]

    def test_only_visible_hours(self):
        on,late=self.block["views"]
        self.assertTrue(c.no_station(on["counts"])[self.t==83].item())
        self.assertTrue(c.no_station(late["counts"])[self.t==84].item())
        self.assertFalse(c.no_station(late["counts"])[self.t==83].item())
        np.testing.assert_array_equal(late["counts"][1:],on["counts"][:-1])
        changed=self.raw.copy()
        changed[83:]=~changed[83:]
        for lag in (0,1):
            t=self.t[self.t<=83+lag]
            np.testing.assert_array_equal(c.available_counts(self.raw,self.selected,t-1-lag),
                                          c.available_counts(changed,self.selected,t-1-lag))

    def test_partial_coverage_and_no_selected_stations(self):
        counts=np.array([[0,0,1],[0,2,0],[1,0,0],[0,0,0]])
        np.testing.assert_array_equal(c.no_station(counts),[False,False,False,True])
        self.assertTrue(c.no_station(c.available_counts(self.raw,self.selected&False,self.t-1)).all())
        with self.assertRaises(ValueError):
            c.available_counts(self.raw.astype(float),self.selected,self.t-1)
        with self.assertRaises(ValueError):
            c.available_counts(self.raw,self.selected,np.array([1]))

    def test_drop_full_added_logit(self):
        off=np.array([-2.,1.,0.])
        add=np.array([19.,-5.,3.])
        counts=np.array([[0,0,0],[1,0,0],[0,0,0]])
        base,plain,guard=c.switch(off,add,counts)
        np.testing.assert_array_equal(guard, [base[0],plain[1],base[2]])
        self.assertNotEqual(base[0],plain[0])
        with self.assertRaises(ValueError):
            c.switch(off,np.array([np.nan,1.,2.]),counts)

    def test_clock_state_matters(self):
        t=np.arange(61,67)
        ok=np.ones(len(t),bool)
        p=np.array([.8,.7,0.,.8,0.,0.])
        q=np.array([0.,.7,0.,.8,0.,0.])
        a,b=c.cooldown(t,ok,p,.7),c.cooldown(t,ok,q,.7)
        self.assertTrue(a["raw"][1] and b["raw"][1])
        self.assertFalse(a["fired"][1])
        self.assertTrue(b["fired"][1])
        self.assertNotEqual(a["next_hour"][1],b["next_hour"][1])
        self.assertTrue(a["fired"][3])
        self.assertFalse(b["fired"][3])
        self.assertFalse(c.cooldown(t,ok,q,.75)["raw"][1])
        self.assertFalse(c.cooldown(t,ok,q,np.inf)["raw"].any())

    def test_frozen_anchor(self):
        wind=c.fit_wind(self.blocks)
        beta=wind["beta"].copy()
        aux={k:c.fit_addition(self.blocks,wind,k) for k in ("station","noise","coverage")}
        self.assertEqual(beta,wind["beta"])
        for comp in aux.values():
            self.assertEqual(comp["n"],wind["n"])
            self.assertEqual(comp["n_pos"],wind["n_pos"])
        for v in [*self.block["views"],self.gap]:
            scores=c.predict(v,wind,aux)
            missing=c.no_station(v["counts"])
            np.testing.assert_array_equal(scores["guard"][~missing],scores["plain"][~missing])
            for k in ("guard","noise","coverage"):
                np.testing.assert_array_equal(scores[k][missing],scores["wind"][missing])
        scores=c.predict(self.gap,wind,aux)
        self.assertTrue((scores["plain"]!=scores["guard"]).any())

    def test_station_values_cannot_change_anchor(self):
        wind=c.fit_wind(self.blocks)
        for v in self.block["views"]:
            v["s"]*=-2.
            v["m"]+=1.
        self.assertEqual(wind,c.fit_wind(self.blocks))
        self.block["views"][1]["w"][2,0]+=1.
        with self.assertRaises(ValueError):
            c.fit_wind(self.blocks)

    def test_training_failure(self):
        with self.assertRaises(c.FitFailure):
            c.fit_wind([])
        self.block["y"][:]=False
        with self.assertRaises(c.FitFailure):
            c.fit_wind(self.blocks)

    def test_offset_derivatives(self):
        theta=np.linspace(-.4,.4,14)
        delta=np.linspace(.1,-.4,14)*1e-5
        offset=[np.linspace(-2.,1.,len(self.block["y"]))]
        def obj(beta):
            return c.objective(beta,self.blocks,"station",offset)
        _,g,h=obj(theta)
        p,gp,_=obj(theta+delta)
        n,gn,_=obj(theta-delta)
        self.assertLess(abs((p-n)/2 - g@delta),1e-9)
        np.testing.assert_allclose((gp-gn)/2,h@delta,atol=1e-9,rtol=0.)


if __name__=="__main__":
    unittest.main()
