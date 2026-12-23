"""Synthetic and independent aggregate checks using only adjacent polar evidence."""
import unittest

import state as s
import numpy as np


class Rules(unittest.TestCase):
    def test_future_label_only_filters_scoring(self):
        ix = np.arange(5,11)
        ready = np.array([False, True, True, False, True, True])
        m = s.groups(ix,ready,np.array([9]))
        self.assertEqual(np.flatnonzero(m["A"][:,0]).tolist(),[0,3])
        self.assertEqual(np.flatnonzero(m["B"][:,0]).tolist(),[4,5])
        self.assertEqual(np.flatnonzero(m["C"][:,0]).tolist(),[1,2])
        self.assertEqual(m["C"].sum(),6)
        self.assertEqual(m["H1"].sum(),0)
        self.assertEqual(m["H23"].sum(),2)
        self.assertEqual(np.argwhere(m["H2"]).tolist(),[[2,1]])
        self.assertEqual(np.argwhere(m["H3"]).tolist(),[[1,2]])

    def test_empty_stratum_and_rmse_rule(self):
        weights = np.zeros((3,157))
        weights[:,:2] = [[1,1],[0,2],[2,0]]
        sq = np.zeros((2,3,4))
        sq[0,:,0] = [1,4,9]
        mask = np.array([[1,1,1],[0,0,0]],bool)
        n,rmse,pooled,g,_ = s.calculate(sq,mask,np.array([0,1]),weights,np.array([2,2,2]),"mean3")
        self.assertEqual(rmse[0,0],2)
        self.assertAlmostEqual(pooled[0,0],np.sqrt(14/3))
        self.assertAlmostEqual(g[0,0],14/6)
        self.assertEqual(n[1].sum(),0)
        self.assertEqual(s.summaries(rmse[:,0])[3],1)
        self.assertEqual(s.summaries(np.where(n.sum(1)>0,g[:,0],np.nan))[3],1)

    def test_calendar_not_compacted(self):
        t = np.arange(59,26304-3)
        self.assertEqual(np.bincount(t//168).tolist(),[109]+[168]*155+[93])
        self.assertNotEqual((t//168)[109],109//168)


class Delivered(unittest.TestCase):
    def test_direct_event_and_error_arithmetic(self):
        for target in ("ae","dst"):
            with np.load(s.POLAR/"outputs"/(target+"_evidence.npz"),allow_pickle=False) as z:
                t,ready = z["indices"],z["ready"]
                errors = z["errors"][-4:].mean(axis=1)
                event_set = set(z["events"].tolist())
            horizon = np.array([[bool(ok) and k+h in event_set for h in (1,2,3)]
                                for k,ok in zip(t.tolist(),ready)])
            c = horizon.any(1)
            masks = {key:np.repeat(m[:,None],3,axis=1) for key,m in
                     (("A",~ready),("B",ready & ~c),("C",c),("all",np.ones_like(ready)))}
            for label,leads in (("H1",[0]),("H2",[1]),("H3",[2]),("H23",[1,2])):
                mask = np.zeros_like(horizon)
                mask[:,leads] = horizon[:,leads]
                masks[label] = mask
            rows = [r for r in s.read(s.OUT/"contrasts.csv") if r["target"]==target]
            self.assertEqual(len(rows),24)
            for row in rows:
                key = row["layer"]
                mask = masks[key]
                self.assertEqual(int(row["n_channels"]),mask.sum())
                self.assertEqual(int(row["n_origins"]),mask.any(1).sum())
                ctrl = errors[s.MODELS.index(row["control"])]
                dyn = errors[-1]
                gain = (ctrl[mask]**2-dyn[mask]**2).sum()/(3*len(t))
                def rmse(err):
                    if key.startswith("H"):
                        return np.sqrt(np.mean(err[mask]**2))
                    return np.sqrt(np.mean(err[mask[:,0]]**2,axis=0)).mean()
                self.assertAlmostEqual(gain,float(row["G"]),8)
                self.assertAlmostEqual(rmse(dyn)-rmse(ctrl),float(row["delta_rmse"]),9)

    def test_early_overlap_by_timestamp(self):
        for summary in s.read(s.OUT/"early_overlap.csv"):
            target = summary["target"]
            truth = {r["event_start_utc"] for r in s.reference("events",target)
                     if int(r["confirmed_with_december"])}
            early = {s.MODELS[0]:set(),s.MODELS[-1]:set()}
            for row in s.reference("alert_ledger",target):
                if row["model"] in early and row["outcome"]=="hit" and row["issue_end_utc"]<row["event_start_utc"]:
                    early[row["model"]].add(row["event_start_utc"])
            unit,dyn = early.values()
            self.assertEqual([len(dyn&unit),len(dyn-unit),len(unit-dyn),len(truth-(unit|dyn))],
                [int(summary[k]) for k in ("both","dynamic_only","identity_only","neither")])

    def test_independent_ae_identity_draws(self):
        # Recompute the complete primary A/B/C block intervals by sampling block IDs directly.
        with np.load(s.POLAR/"outputs/ae_evidence.npz",allow_pickle=False) as z:
            t,ready = z["indices"],z["ready"]
            aligned = np.isin(t[:,None]+[1,2,3],z["events"]).any(1)
            sq = z["errors"][[4,7]].mean(1)**2
        ids = np.random.default_rng(20261223).choice(157,size=(5000,157),replace=True)
        n_total = np.bincount(t//168,minlength=157)[ids].sum(1)
        rows = {r["layer"]:r for r in s.read(s.OUT/"contrasts.csv")
                if r["target"]=="ae" and r["control"]=="gnn_identity"}
        for name,use in [("A",~ready),("B",ready & ~aligned),("C",ready & aligned)]:
            index = t[use]//168
            sizes = np.bincount(index,minlength=157)[ids].sum(1)
            gain = np.zeros(5000)
            delta = np.zeros(5000)
            for j,sign in ((0,1),(1,-1)):
                for h in range(3):
                    blocks = np.bincount(index,weights=sq[j,use,h],minlength=157)
                    losses = blocks[ids].sum(1)
                    gain += sign*losses/(3*n_total)
                    delta -= sign*np.sqrt(losses/sizes)/3
            for values,k in ((gain,"G"),(delta,"delta")):
                expected = [float(rows[name][k+tail]) for tail in ("_lo","_hi")]
                np.testing.assert_allclose(np.quantile(values,[.025,.975]),expected,atol=1e-9,rtol=0)


if __name__=="__main__":
    unittest.main()
