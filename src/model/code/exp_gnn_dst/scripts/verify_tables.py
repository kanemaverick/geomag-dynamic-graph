"""Independently check forecast metrics, lead times, matching denominators and circular CIs."""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from ensemble_recheck import read_rows


def check_warnings(src, data, t, seeds):
    with np.load(data, allow_pickle=False) as z:
        dt = pd.to_datetime(z["time"],utc=True)
        dst = z["dst"]
    idx = dt.get_indexer(t)
    assert np.min(idx)>24
    original = pd.read_csv(src/"event_warnings.csv").query("seed == 'ensemble'")
    f = pd.read_csv(src/"warning_audit_frozen_24h_summary.csv")
    a = pd.read_csv(src/"warning_at_risk_3h_cooldown_summary.csv")
    keys = ["model","threshold_nT","mode"]
    shared = ["hits","misses","n_merged_alerts","false_alarms","lead_mean_h","pod","far","csi"]
    pd.testing.assert_frame_equal(f.set_index(keys)[shared].sort_index(),
                                  original[original["mode"]!="pre_3h_exact"].set_index(keys)[shared].sort_index())
    ensemble = sum(int(s.startswith("ensemble")) for s in a.seed_basis)
    assert ensemble==18 and len(a)==72 and len(f)==36
    for thr in [-50,-100]:
        ok = np.isfinite(dst) & (dst>thr)
        ready = np.convolve(ok.astype(int),np.ones(24,dtype=int),"full")[:len(ok)]==24
        true = np.flatnonzero((dst<=thr)&np.roll(ready,1)&(dt.year>=2023))
        assert np.isin(true[:,None]-np.arange(1,4),idx).all()
        print("threshold",thr,"all events",len(true),"all have leads 1,2,3, at-risk hours",ready[idx].sum())
        for filt, table in [(False,f),(True,a)]:
            for row in table[table.threshold_nT==thr].itertuples():
                g = seeds[row.model]
                p = np.mean(list(g.values()),axis=0) if row.seed_basis.startswith("ensemble") else g[int(row.seed_basis[5:])]
                h = 3 if filt or row.mode=="pre_upto_3h" else 1
                tr = idx[(ready[idx] if filt else ok[idx]) & (p[:,:h].min(1).astype("f4")<=thr)]
                if filt:
                    episodes=[]
                    for it in tr:
                        if not episodes or it>=episodes[-1][0]+3:
                            episodes.append([it])
                    assert row.n_at_risk_hours==ready[idx].sum() and row.n_raw_triggers==len(tr)
                    assert len(episodes)==row.n_alerts
                else:
                    episodes=np.split(tr,np.flatnonzero(np.diff(tr)>24)+1) if len(tr) else []
                    assert len(episodes)==row.n_merged_alerts
                matched={}
                remaining=set(true)
                for ep in episodes:
                    pair = next(((s,j) for s in ep for j in range(s+1,s+h+1) if j in remaining),None)
                    if pair:
                        s,j=pair
                        remaining.remove(j)
                        matched[j]=j-s
                assert row.n_events==len(true) and row.hits==len(matched) and row.misses==len(remaining)
                assert row.false_alarms==len(episodes)-len(matched)
                assert [row.lead_1h,row.lead_2h,row.lead_3h]==[list(matched.values()).count(j) for j in [1,2,3]]
                if len(episodes):
                    assert abs(row.far-row.false_alarms/len(episodes))<1e-12
                if row.model=="gnn_dynamic_obs" and row.seed_basis.startswith("ensemble") and h==3:
                    print("cooldown" if filt else "24h", "triggers",len(tr),"episodes",len(episodes),
                          "hits/misses/FA",row.hits,row.misses,row.false_alarms,"leads",row.lead_1h,row.lead_2h,row.lead_3h)
    print("PASS independent comparison of 36 frozen and 72 cooldown rows")


def check_bootstrap(src, t, obs, seeds):
    ex = (t>=pd.Timestamp("2024-05-08 21:00Z")) & (t<=pd.Timestamp("2024-05-14 23:00Z"))
    assert ex.sum()==147
    for cut,name in [(False,"bootstrap_paired_ci"),(True,"bootstrap_ex_may2024")]:
        keep = ~ex if cut else np.ones_like(ex)
        n = int(keep.sum())
        ref=pd.read_csv(src/(name+".csv"))
        if not cut:
            ref=ref[ref.eval_type=="seed_ensemble"]
        ref=ref.set_index(["comparison","horizon"])
        starts=np.random.default_rng(20261223).integers(0,n,size=(2000,(n+47)//48))
        metrics={}
        for m,g in seeds.items():
            # Recover binary32 row values from the shortest round-trip decimal strings.
            ens = np.stack(list(g.values())).astype("f4").mean(axis=0)
            sq = ((ens[keep]-obs[keep,1:].astype("f4"))**2).astype("f8")
            prefix=np.vstack([np.zeros((1,3)),np.cumsum(np.vstack((sq,sq[:47])),axis=0)])
            block_sse = prefix[48:]-prefix[:-48]
            boot = np.sqrt(block_sse[starts].mean(axis=1)/48)
            metrics[m]=np.column_stack([boot,boot.mean(axis=1)])
        gap = 0.
        for m,val in metrics.items():
            if m=="gnn_dynamic_obs":
                continue
            ci=np.percentile(metrics["gnn_dynamic_obs"]-val,[2.5,97.5],axis=0)
            for j,h in enumerate(("h1","h2","h3","mean3")):
                row=ref.loc[("gnn_dynamic_obs_vs_"+m,h)]
                gap=max(gap,abs(ci[0,j]-row.delta_ci95_lo),abs(ci[1,j]-row.delta_ci95_hi))
        print(name,"N",n,"blocks",starts.shape[1],"resample size",starts.shape[1]*48,
              "max CI endpoint error nT",gap)
        assert gap<1e-5


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("final",type=Path)
    ap.add_argument("data",type=Path)
    args=ap.parse_args()
    t,y,seeds=read_rows(args.final/"predictions_test.csv.gz")
    check_warnings(args.final,args.data,t,seeds)
    check_bootstrap(args.final,t,y,seeds)
    print("PASS")
