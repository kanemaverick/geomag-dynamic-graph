"""Synthetic edge cases and independent checks of the delivered event and hour tables."""
import csv
from collections import Counter
from datetime import datetime
import gzip
from pathlib import Path
import unittest

import numpy as np
import replay as r


class Rules(unittest.TestCase):
    def test_threshold_history(self):
        d = np.zeros(76)
        d[24] = d[48] = d[73] = -50
        events,ok = r.timeline(d,-50)
        self.assertEqual(list(events),[24,73])
        self.assertEqual(list(np.flatnonzero(ok)),[23,72])
        d[60] = np.nan
        self.assertEqual(list(r.timeline(d,-50)[0]),[24])

    def test_transitive_merge_one_to_one(self):
        eps = r.group([0,18,19,20,44,68,93],r.PRIMARY)
        self.assertEqual(eps,[[0,18,19,20,44,68],[93]])
        L,used = r.match(eps,[21,69,96])
        # Start 0 belongs to the merged alarm, but trigger 18 determines L.
        self.assertEqual((L.tolist(),used),([3,0,3],[(0,18),(2,93)]))

    def test_fixed_cooldown_labels_do_not_depend_on_matching(self):
        hours = np.arange(7)
        ready = np.ones(7,dtype=bool)
        eps = r.group([0,1,2,3,5,6],r.COOL)
        self.assertEqual(eps,[[0],[3],[6]])
        h,y,issue = r.opportunities(hours,ready,[5],[ep[0] for ep in eps])
        self.assertEqual(h.tolist(),list(range(7)))
        self.assertEqual(y.astype(int).tolist(),[0,0,1,1,1,0,0])
        self.assertEqual(issue.astype(int).tolist(),[1,0,0,1,0,0,1])
        self.assertEqual((issue & ~y).sum()/(~y).sum(),2/4)
        self.assertEqual((issue & ~y).sum()/issue.sum(),2/3)
        self.assertEqual((r.opportunities(hours,ready,[5],[])[1]).tolist(),y.tolist())

    def test_exact_and_lead(self):
        self.assertEqual(r.exact(0,0),1)
        self.assertEqual(r.exact(4,0),.125)
        self.assertEqual(r.exact(1,4),.375)
        a,b = np.array([0,1,2,3,3]),np.array([1,0,3,2,3])
        d = r.difference(a,b)
        self.assertEqual([d[k] for k in ("I_10","I_01","both_dyn_earlier",
                                          "both_ref_earlier","both_equal")],[1]*5)
        self.assertEqual(r.event_stats(a)[2].tolist(),[0,0,1,2,2])

    def test_calendar_and_zero_denominators(self):
        self.assertEqual((r.K,r.N-r.BLOCK*(r.K-1)),(53,72))
        self.assertEqual(r.match([[335]],[336])[0].tolist(),[1])
        self.assertEqual(r.tally([335])[:2].tolist(),[1,0])
        self.assertEqual(r.tally([336])[:2].tolist(),[0,1])
        self.assertTrue(np.isnan(r.ratio(np.array([0]),np.array([0]))[0]))
        x = {}
        r.interval(x,"m",np.array([.2,.3,np.nan,.7]))
        self.assertEqual(x["m_B"],2)
        self.assertAlmostEqual(x["m_lo"],.31)


class Delivery(unittest.TestCase):
    def test_published(self):
        path = Path(__file__).resolve().parent
        def read(name):
            with (path/name).open(encoding="utf-8",newline="") as f:
                return list(csv.DictReader(f))
        events = read("lead_events.csv")
        metrics = read("summary.csv")
        diffs = read("paired.csv")
        self.assertEqual((len(events),len(metrics),len(diffs)),(134,36,32))
        def case(row):
            return row["protocol"],int(row["threshold_nT"])
        summaries = {(case(m),m["model"]):m for m in metrics}
        groups = {(rule,q) for rule in (r.PRIMARY,r.COOL) for q in (-50,-100)}
        self.assertEqual({case(e) for e in events},groups)
        # Directly expand sampled blocks from the event-wide table, bypassing
        # replay's block totals, weight matrix and estimate functions.
        draws = np.random.Generator(np.random.PCG64(20261223)).integers(53,size=(5000,53))
        for g in sorted(groups):
            ev = [e for e in events if case(e)==g]
            self.assertEqual(len(ev),50 if g[1]==-50 else 17)
            offset = [(datetime.fromisoformat(e["event_start_utc"][:19])-datetime(2023,1,1)).days//14 for e in ev]
            self.assertEqual(offset,[int(e["block"])-1 for e in ev])
            n = np.bincount(offset,minlength=53)[draws].sum(axis=1)
            self.assertTrue((n>0).all())
            def array(model):
                return np.array([int(e[model] or "0") for e in ev])
            for m in r.METHODS:
                x = array(m)
                v = summaries[g,m]
                self.assertEqual(int(v["hits"]),int((x!=0).sum()))
                self.assertEqual(int(v["early"]),int((x>1).sum()))
                self.assertEqual(int(v["advance_total_h"]),sum(max(0,z-1) for z in x))
            for pair in (p for p in diffs if case(p)==g):
                x,y = array(pair["dynamic"]),array(pair["reference"])
                for key,op in (("I",lambda z:(z>0)*1),("E",lambda z:(z>1)*1),
                               ("T_h",lambda z:np.clip(z-1,0,None))):
                    d = op(x)-op(y)
                    self.assertAlmostEqual(float(pair["delta_"+key]),d.mean())
                    if key!="T_h":
                        self.assertEqual(int(pair[key+"_discordant"]),(d!=0).sum())
                    totals = np.bincount(offset,weights=d,minlength=53)[draws].sum(axis=1)
                    lo,hi = np.percentile(totals/n,[2.5,97.5])
                    self.assertAlmostEqual(float(pair["delta_"+key+"_lo"]),lo)
                    self.assertAlmostEqual(float(pair["delta_"+key+"_hi"]),hi)
        true = Counter()
        fpos = Counter()
        hit = Counter()
        eligible = Counter()
        times = {}
        for e in events:
            if e["protocol"]==r.COOL:
                times.setdefault(int(e["threshold_nT"]),[]).append(datetime.fromisoformat(e["event_start_utc"][:19]))
        with gzip.open(path/"cooldown_hours.csv.gz","rt",encoding="utf-8") as f:
            for h in csv.DictReader(f):
                q = int(h["threshold_nT"])
                t = datetime.fromisoformat(h["input_start_utc"][:19])
                pos = any(0<(e-t).total_seconds()<=10800 for e in times[q])
                self.assertEqual(pos,int(h["crossing_next_3h"]))
                eligible[q] += 1
                true[q] += pos
                for m in r.METHODS:
                    if int(h[m]):
                        (hit if pos else fpos)[q,m] += 1
        for q in times:
            for m in r.METHODS:
                v = summaries[(r.COOL,q),m]
                self.assertEqual(int(v["n_alerts"]),hit[q,m]+fpos[q,m])
                self.assertEqual(int(v["negative_hours"]),eligible[q]-true[q])
                self.assertAlmostEqual(float(v["FPR"]),fpos[q,m]/(eligible[q]-true[q]))
                if int(v["n_alerts"])==0:
                    self.assertEqual((v["FAR"],v["L_hit_h"]),("",""))


if __name__=="__main__":
    unittest.main(verbosity=2)

