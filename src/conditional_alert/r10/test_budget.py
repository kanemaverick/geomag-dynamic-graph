"""Synthetic tests for a shared ranking and two validation policies."""
import unittest
from math import inf
if __package__:
    from . import budget as b
else:
    import budget as b


def stream(points, n=240):
    return [points.get(t,0.) for t in range(61,61+n)]


class ValidationBudgets(unittest.TestCase):
    def pair(self,a,f,events=(80,110)):
        return b.paired_validation(stream(a),stream(f),[True]*240,events)

    def test_all_policies_use_single_candidate_table(self):
        ref=stream({78:.9,79:.9,108:.9})
        x=stream({61:1.,78:.8,79:.8})
        a,f,p=b.policies(ref,x,[True]*240,(80,110))
        self.assertEqual(tuple(p),b.POLICIES)
        self.assertEqual((a.select().trial.raw,a.select().trial.issued,a.select().trial.false),(3,2,0))
        self.assertEqual((p["V"].trial.raw,p["V"].trial.false),(3,1))
        self.assertEqual(p["B"].trial.cutoff,inf)
        self.assertEqual(p["R"].budget,b.Budget(3,None))
        self.assertEqual(p["I"].budget,b.Budget(None,2))
        self.assertTrue(all(any(x.trial is t for t in f.trials) for x in p.values()))

    def test_distinct_ceilings(self):
        _,_,p=b.policies(stream({78:1.,79:1.,80:1.}),stream({78:1.,108:.7}),[True]*240,(80,110))
        self.assertEqual([p[k].trial.early for k in b.POLICIES],[2,1,2,1,1])
        _,_,p=b.policies(stream({78:1.}),stream({78:1.,79:1.}),[True]*240,(80,))
        self.assertEqual([p[k].trial.early for k in b.POLICIES],[1,0,0,1,0])
        with self.assertRaises(ValueError):
            b.Budget(2,1,2)

    def test_issue_limit_binds_without_raw_limit(self):
        a,c,old,new=self.pair({78:1.,79:1.,80:1.},{78:1.,108:.7})
        self.assertEqual(b.reference_budget(a),b.Budget(3,1))
        self.assertEqual((old.trial.raw,old.trial.issued,old.trial.early),(2,2,2))
        self.assertEqual((new.trial.raw,new.trial.issued,new.trial.early),(1,1,1))
        self.assertIn(old.trial,c.trials)
        self.assertIn(new.trial,c.trials)

    def test_raw_limit_binds_despite_equal_issuance(self):
        _,_,old,new=self.pair({78:1.},{78:.6,79:.6})
        self.assertEqual((old.trial.raw,old.trial.issued),(2,1))
        self.assertEqual(new.budget,b.Budget(1,1))
        self.assertEqual(new.trial.cutoff,inf)
        self.assertEqual(new.reason,"no_nonempty_feasible_cutoff")

    def test_zero_reference_never_relaxes_limits(self):
        _,_,old,new=self.pair({78:0.},{78:.6})
        self.assertEqual(new.budget,b.Budget(0,0))
        self.assertEqual(old.trial.early,1)
        self.assertEqual(new.trial.raw,0)
        self.assertEqual(new.apply([1.,1.],[True,True]),((),()))

    def test_no_evaluation_truncation_or_future_prefix_effect(self):
        _,_,_,new=self.pair({78:1.},{78:.6,108:.5})
        self.assertEqual(new.trial.cutoff,.6)
        raw,issued=new.apply([.6]*145,[True]*145)
        self.assertEqual((len(raw),len(issued)),(145,49))
        a,c=new.apply([.6]*60+[.3]*85,[True]*145)
        self.assertEqual(a,tuple(t for t in raw if t<121))
        self.assertEqual(c,tuple(t for t in issued if t<121))

    def test_legacy_caps_and_tied_boundary(self):
        large=b.validation([1.]*105,[True]*105,(80,))
        self.assertFalse(large.trials[-1].feasible)
        self.assertEqual(large.select().trial.cutoff,inf)
        levels=b.validation(range(1,151),[True]*150,(180,))
        self.assertEqual((len(levels.trials),levels.trials[-1].cutoff),(105,47.))
        x=b.validation(stream({78:1.,**{120+3*i:.5 for i in range(10)},195:.4}),[True]*240,(80,))
        self.assertEqual([t.false for t in x.trials],[0,0,10,11])
        self.assertTrue(x.trials[-2].feasible)
        self.assertFalse(x.trials[-1].feasible)

    def test_no_early_window(self):
        val=b.validation(stream({80:.8}),[t not in (78,79) for t in range(61,301)],(80,))
        self.assertEqual(val.select().reason,"no_early_opportunity")
        self.assertEqual(val.select().trial.raw,0)

    def test_cooldown_can_turn_a_tied_pair_into_a_false_alarm(self):
        v=b.validation(stream({77:1.,78:1.,80:.5}),[True]*240,(80,))
        self.assertEqual((v.trials[1].raw,v.trials[1].issued,v.trials[1].false),(2,1,1))
        self.assertEqual((v.trials[2].hits,v.trials[2].early),(1,0))
        self.assertEqual(v.select().apply(stream({77:1.,78:1.,80:.5}),[True]*240)[1],(77,80))

    def test_invalid_calendar_and_inputs(self):
        for bad in (([1.],[True],(70,)),([float("nan")],[True],()),([1.],[True,True],()),
                    ([.1]*50,[True]*50,(80,100))):
            with self.assertRaises(ValueError):
                b.validation(*bad)
        for limits in ((1,2),(105,1),(3,0)):
            with self.assertRaises(ValueError):
                b.Budget(*limits)


if __name__=="__main__":
    unittest.main()
