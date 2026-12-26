"""Pure, deterministic synthetic tests for local timing and action accounting."""
import unittest
import numpy as np
from . import model, year_block, training_plan, fit, score, FitFailure, timeline, event_trace


def sample(year=2000,n=250,events=(40,85,125,172,214,249),skip=()):
    t=np.arange(61,n-2,dtype=np.int32)
    e=np.asarray(events,dtype=np.int32)
    dst=np.zeros(n)
    dst[e]=-50.
    ok=(dst[t[:,None]-np.arange(2,26)]>-50.).all(axis=1)
    ok[np.isin(t,skip)]=False
    lead=np.full(len(t),99,dtype=np.int8)
    key=np.full(len(t),-1,dtype=np.int32)
    for u in e:
        rows=(t>=u-4)&(t<=u+1)
        key[rows]=u
        lead[rows]=u-t[rows]
    return dict(year=year,t=t,eligible=ok,complete=t+4<n,events=e,event_t=key,lead=lead,z=dst[t-1])


class TestLocalRank(unittest.TestCase):
    def test_equal_within_and_between_events(self):
        a=year_block(**sample(skip=(82,125,126,170)))
        plan=training_plan([a],2000,2000)
        self.assertEqual(plan["n_paired"],4)
        self.assertEqual(len(plan["y"]),len(a["rows"]))
        for row in plan["events"]:
            edges=[p for p in plan["pairs"] if p["event"]==row["event"]]
            self.assertEqual(len(edges),row["pairs"])
            if not row["paired"]:
                continue
            self.assertAlmostEqual(sum(q["weight"] for q in edges),.25)
            for name in {q["category"] for q in edges}:
                within=[q["weight"] for q in edges if q["category"]==name]
                self.assertAlmostEqual(sum(within),.25/row["available_classes"])
                self.assertEqual(len(set(within)),1)
        e125=next(r for r in plan["events"] if r["event"]==125)
        self.assertEqual(e125["available_classes"],1)
        self.assertTrue(all(p["positive_t"] not in (170,125,126) and
                            p["negative_t"] not in (82,125,126) for p in plan["pairs"]))

    def test_equal_hour_keys_across_years(self):
        pieces=[year_block(**sample(y)) for y in (2000,2001)]
        plan=training_plan(pieces,2000,2001)
        edges=plan["pairs"]
        self.assertEqual(len({(p["year"],p["positive_t"],p["negative_t"]) for p in edges}),len(edges))
        self.assertTrue(all(plan["y"][i] for i in plan["pos"]))
        self.assertFalse(any(plan["y"][i] for i in plan["neg"]))
        for candidate in (pieces[::-1],pieces[:1],pieces[:1]*2):
            with self.assertRaises(ValueError):
                training_plan(candidate,2000,2001)

    def test_event_and_label_rejection(self):
        for name,offset,value in [("t",2,61),("events",1,40),("lead",85-61,1),
                                  ("event_t",86-61,125),("z",86-61,0.),("complete",-1,True)]:
            data=sample()
            data[name][offset]=value
            with self.assertRaises(ValueError,msg=name):
                year_block(**data)

    def test_boundary_and_empty_pairs(self):
        d=sample(events=(85,249),skip=(81,82,85,86))
        b=year_block(**d)
        plan=training_plan([b],2000,2000)
        self.assertEqual(plan["n_paired"],0)
        self.assertEqual(plan["y"].sum(),2)
        self.assertLessEqual(b["t"].max(),245)
        self.assertIn(245,b["t"])
        x=np.zeros((len(plan["y"]),49))
        with self.assertRaises(FitFailure):
            fit(x,plan,with_pair=True)
        self.assertEqual(fit(x,plan,with_pair=False)["n"],len(x))
        empty=training_plan([year_block(**sample(events=()))],2000,2000)
        with self.assertRaises(FitFailure):
            fit(np.zeros((len(empty["y"]),49)),empty,with_pair=False)

    def test_head_and_derivatives(self):
        plan=training_plan([year_block(**sample())],2000,2000)
        rng=np.random.default_rng(7)
        x=rng.normal(size=(len(plan["y"]),49))
        theta=rng.normal(0.,.1,50)
        v=rng.normal(0.,1e-5,50)
        dx=model.differences(x,plan)
        args=(x,plan["y"],dx,plan["weight"])
        a,g,h=model.objective(theta,*args,True)
        b,g0,h0=model.objective(theta,*args,False)
        self.assertAlmostEqual(a-b,model.PAIR*(plan["weight"]@np.logaddexp(0.,dx@theta[1:])))
        self.assertEqual(g[0],g0[0])
        np.testing.assert_array_equal(h[:,0],h0[:,0])
        p,gp,_=model.objective(theta+v,*args,True)
        n,gn,_=model.objective(theta-v,*args,True)
        self.assertLess(abs((p-n)/2 - g@v),1e-10)
        np.testing.assert_allclose((gp-gn)/2,h@v,atol=1.e-10,rtol=0.)
        for paired in (False,True):
            head=fit(x,plan,with_pair=paired)
            self.assertLessEqual(head["max_grad"],1.e-8)
            s,_=score(x,head)
            self.assertTrue(((s>0.)&(s<1.)).all())

    def test_rank_mapping(self):
        s,log=model.positive_rank(np.array([-12.,0.,0.,7.]))
        self.assertEqual(log["ties"],1)
        self.assertLess(s[0],s[1])
        self.assertEqual(s[1],s[2])
        self.assertLess(s[2],s[3])
        for bad in ([np.inf],[np.nan],[1.e300]):
            with self.assertRaises(ValueError):
                model.positive_rank(np.asarray(bad))

    def test_equal_width_and_masked_noise(self):
        t=np.arange(61,251)
        mask=np.ones((len(t),14),bool)
        mask[:,2]=False
        mask[3::5,6]=False
        raw=model.pseudo_raw(2000,t,mask)
        np.testing.assert_array_equal(np.isfinite(raw),mask)
        np.testing.assert_array_equal(raw[1::2],model.pseudo_raw(2000,t[1::2],mask[1::2]))
        par=model.fit_pseudo(raw[:90])
        noise=model.transform_pseudo(raw,par)
        self.assertFalse(noise[:,2].any())
        x=np.ones((len(t),49))
        for arm in ("paired","point","W","M","N42"):
            out=model.design(x,arm,noise)
            self.assertEqual(out.shape,x.shape)
            if arm in ("W","M"):
                self.assertFalse(out[:,model.RESPONSE].any())
            if arm=="N42":
                np.testing.assert_array_equal(out[:,model.RESPONSE],noise)
            if arm=="W":
                self.assertFalse(out[:,model.COVER].any())
        self.assertTrue((x==1.).all())

    def fire(self,when,rule="cool3"):
        t=np.arange(61,160)
        e=np.array([85,119])
        log=timeline(t,np.ones(len(t),bool),e,np.isin(t,when),rule)
        return log,event_trace(e,log)

    def test_four_hours_early_and_recovery(self):
        log,cases=self.fire([81,82,83,84])
        self.assertEqual(log["blocked_by"],{82:81,83:81})
        self.assertEqual(cases[0]["too_early_raw"],[81,82])
        self.assertEqual(cases[0]["too_early_fired"],[81])
        self.assertEqual(cases[0]["blocked_by_premature"],[83])
        self.assertTrue(cases[0]["recovered"])
        self.assertFalse(cases[0]["lost_early"])

    def test_three_hours_early(self):
        log,cases=self.fire([82,83,84,85,86])
        self.assertEqual(cases[0]["blocked_by_premature"],[83,84])
        self.assertEqual(cases[0]["lead"],0)
        self.assertTrue(cases[0]["only_same"] and cases[0]["lost_after_premature"])
        self.assertFalse(cases[0]["lost_hit"])
        self.assertEqual(log["counts"]["raw_bad"],2)

    def test_suppressed_trigger_does_not_restart_clock(self):
        _,cases=self.fire([80,81,82,83,84])
        self.assertEqual(cases[0]["lead"],2)
        self.assertEqual(cases[0]["blocked_early"],[84])
        self.assertEqual(cases[0]["too_early_fired"],[])
        self.assertFalse(cases[0]["affected"])
        with self.assertRaises(ValueError):
            timeline(np.arange(61,100),np.zeros(39,bool),np.array([85]),np.ones(39,bool))

    def test_chain_match_and_unused_second_event(self):
        log,_=self.fire([61,84,108,118,143],"merge24_same_raw")
        self.assertEqual(log["alerts"][0]["first"],61)
        self.assertEqual(log["alerts"][0]["matched_t"],84)
        self.assertEqual(log["matched"],{85:84})
        self.assertEqual(log["false_at"],[143])


if __name__=="__main__":
    unittest.main()
