"""Standalone read-only reproduction from the evidence folder, Python + NumPy only."""
from __future__ import annotations
import csv
import gzip
import os
from pathlib import Path
import sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np

M=365*288
ROOT=Path(".")
START=np.datetime64("2005-01-01T00:00")
JULY=181*288


def minute(s):
    return int((np.datetime64(s.removesuffix("Z"))-START)/np.timedelta64(1,"m"))


def rows(name):
    fn=gzip.open if name.endswith(".gz") else open
    with fn(ROOT/name,"rt",encoding="ascii",newline="") as f:
        yield from csv.DictReader(f)


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=0,equal_nan=True)


def restore():
    D=np.full(M,np.nan)
    A=np.full(M,np.nan)
    for i,r in enumerate(rows("support.csv.gz"),13):
        assert minute(r["utc"])==i*5
        if min(int(r[k+"_stations"]) for k in ("day","night"))>=10:
            D[i]=int(r["day_edges"])/int(r["day_pairs"])-int(r["night_edges"])/int(r["night_pairs"])
        A[i]=float(r["activity_p90"] or "nan")
    assert i==M-1
    # Independent moving-window reconstruction, inclusive at t.
    score=np.full((M,2),np.nan)
    for i in range(23,M-3):
        score[i,0]=np.mean(D[i-2:i+1])-np.mean(D[i-10:i-5])
        score[i,1]=np.mean(A[i-2:i+1])
    target=np.zeros(M,dtype=bool)
    lead=np.full(M,-1,dtype=int)
    table=list(rows("events.csv"))
    events=np.array([minute(r["event_utc"]) for r in table])
    assert np.min(np.diff(events))>=180
    for e,r in zip(events,table):
        ix=np.arange((e-1)//5-2,(e-1)//5+1)
        ix=ix[(ix>=23)&(ix<M-3)]
        assert len(ix)==int(r["legal_windows"]) and np.isfinite(score[ix,0]).sum()==int(r["score_windows"])
        target[ix]=True
        lead[ix]=e-5*ix
    saved=np.full_like(score,np.nan)
    for i,r in enumerate(rows("scores.csv.gz")):
        assert minute(r["utc"])==5*i
        assert bool(int(r["legal"]))==bool(int(r["known_legal"]))==(23<=i<M-3)
        assert bool(int(r["eligible"]))==np.isfinite(score[i,0])
        saved[i]=[float(r[k] or "nan") for k in ("S","activity")]
        if 23<=i<M-3:
            assert int(r["y"])==target[i]
            assert int(r["lead_min"] or "-1")==lead[i]
            if target[i]:
                assert minute(r["target_utc"])==5*i+lead[i]
    assert i==M-1
    close(score,saved)
    print("Full 5-minute grid",len(score),"scored",np.isfinite(score[:,0]).sum(),
          "all labels and eligible opportunities reconstructed")
    return score,target,events


def discrete_stats(x,y,block,weights):
    # At every unique positive threshold, count observations ABOVE OR EQUAL by binary search.
    # Negative counts below (plus half at) each threshold give the rank-based ROC AUC.
    thresholds=np.unique(x[y])
    p=len(thresholds)
    tables=np.empty((53,4,p))
    for b in range(53):
        sub=block==b
        pos=np.sort(x[sub&y])
        neg=np.sort(x[sub&~y])
        l=np.searchsorted(pos,thresholds)
        nlo=np.searchsorted(neg,thresholds)
        nhi=np.searchsorted(neg,thresholds,side="right")
        tables[b]=[np.searchsorted(pos,thresholds,side="right")-l,
                   len(pos)-l,len(pos)+len(neg)-l-nlo,(nlo+nhi)/2]
    stats=[]
    for i in range(0,len(weights),128):
        w=weights[i:i+128]
        eq,above,selected,ranks=(w@tables.reshape(53,-1)).reshape(len(w),4,p).transpose(1,0,2)
        P=eq.sum(1)
        T=w@np.bincount(block,minlength=53)
        ap=(eq*above/np.maximum(1,selected)).sum(1)/P
        auc=(eq*ranks).sum(1)/P/(T-P)
        stats.append(np.stack([ap,P/T,ap-P/T,auc],axis=1))
    return np.concatenate(stats)


def annual(score,y):
    ix=np.flatnonzero(np.isfinite(score[:,0]))
    assert np.isfinite(score[ix]).all()
    rng=np.random.default_rng(20261223)
    w=np.ones((5001,53))
    for i in range(1,5001):
        w[i]=np.bincount(rng.choice(53,53,replace=True),minlength=53)
    out={}
    for j,name in enumerate(("S","activity")):
        stats=discrete_stats(score[ix,j],y[ix],ix//2016,w)
        for col,k in enumerate(("ap","rate","ap_minus_rate","auc")):
            out[name+"_"+k]=stats[:,col]
        pr=list(rows("pr_"+name+".csv"))
        precision=[float(r["precision"]) for r in pr]
        recall=[float(r["recall"]) for r in pr]
        close(np.sum(np.diff(recall)*precision[1:]),stats[0,0])
    out["S_ap_common"]=out["S_ap"]
    out["S_minus_activity_ap"]=out["S_ap"]-out["activity_ap"]
    for r in rows("annual.csv"):
        v=out[r["metric"]]
        result=np.r_[v[0],np.quantile(v[1:],[.025,.975])]
        close(result,[float(r[k]) for k in ("estimate","low","high")])
        print(r["metric"],*(format(z,".11g") for z in result))


def alarm_ledger(score,events):
    valid=np.isfinite(score[:,0])
    for j,method in enumerate(("S","activity")):
        x=score[:,j]
        q=np.percentile(x[:JULY][valid[:JULY]],99,method="linear")
        decisions=[]
        i=JULY
        while i<M-3:
            if valid[i] and x[i]>=q:
                decisions.append(i*5)
                i+=3
            else:
                i+=1
        saved=[r for r in rows("issues.csv") if r["method"]==method]
        assert [minute(r["time_utc"]) for r in saved]==decisions
        e=events[events>=JULY*5]
        seen=set()
        for r,t in zip(saved,decisions):
            match=e[(e>t)&(e<=t+15)]
            assert int(r["hit"])==len(match)
            if len(match):
                assert int(r["lead_min"])==match[0]-t and match[0] not in seen
                seen.add(match[0])
        coverage=0
        for event in e:
            options=np.arange((event-1)//5-2,(event-1)//5+1)
            coverage+=int(np.any(valid[options[options>=JULY]]))
        for r in rows("alarm_metrics.csv"):
            if r["method"]!=method:
                continue
            h=len(seen)
            n=len(e) if r["denominator"]=="all" else coverage
            f=len(saved)-h
            close([q,h,f,n,n-h,h/n,f/len(saved),h/(n+f)],
                  [float(r[k]) for k in ("q99","hits","false_alarms","events","misses","POD","FAR","CSI")])
        print(method,"issues",len(saved),"hits",len(seen),"all",len(e),"covered",coverage)


def matched(score):
    t={r["id"]:r for r in rows("pairing.csv") if r["status"]=="matched"}
    did=[]
    day=[]
    for r in rows("case_inclusion.csv"):
        if not int(r["both"]):
            continue
        rec=t[r["id"]]
        e=minute(rec["event_utc"])
        c=minute(rec["control_utc"])
        # Check algebraic link between the event study and scores on the rounded grid.
        value=(score[c//5-1,0]-score[e//5-1,0])*100
        expected=100*sum(sign*(float(r[a+"_night_change"])-float(r[a+"_day_change"]))
                         for a,sign in (("event",1),("control",-1)))
        close(value,expected)
        did.append(value)
        day.append(e//1440)
    row=next(r for r in rows("case_effects.csv") if r["region"]=="night_minus_day")
    close(np.mean(did),float(row["did_pp"]))
    day=np.array(day)
    month=(START+day.astype("timedelta64[D]")).astype("datetime64[M]")
    for name,ids in [("day",day),("month",month)]:
        keys,inv=np.unique(ids,return_inverse=True)
        sums=np.bincount(inv,weights=did)
        counts=np.bincount(inv)
        rng=np.random.default_rng(20261223)
        values=[]
        for _ in range(5000):
            index=rng.choice(len(keys),len(keys))
            values.append(sums[index].sum()/counts[index].sum())
        close(np.quantile(values,[.025,.975]),[float(row[name+"_low_pp"]),float(row[name+"_high_pp"])])
    print("Matched identities and two cluster intervals checked",len(did))


if __name__=="__main__":
    ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(".")
    score,y,events=restore()
    annual(score,y)
    alarm_ledger(score,events)
    matched(score)
    print("PASS")
