"""Independent AP, AUROC and paired calendar replay using issued forecasts, never PR-path inputs."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"opportunity"
START=np.arange("2023-01-01","2025-01-01",dtype="datetime64[h]")
T=np.arange(59,len(START)-3)
SEEDS=(42,123,456)
DYN="gnn_dynamic_obs"
MODELS=("persistence","obrien_mcpherron_2000","ridge_dst_sw","mlp_dst_sw","nograph_station_gru",
        "gnn_identity","gnn_static_geo","gnn_dynamic_perm",DYN)


def ensure(ok,msg):
    if not ok:
        raise ValueError(msg)


def clock(v):
    return pd.to_datetime(v,utc=True).dt.tz_localize(None).to_numpy()


def inputs():
    # With the previous 24 completed hours clear, the first low value in t+1:t+3
    # is necessarily a first crossing. Later low values in this window are not.
    full=pd.read_csv(ROOT/"risk/predictions_test_2023_2024.csv.gz",
                     usecols=["time_start_utc","dst_t","quiet_24h_eligible"])
    np.testing.assert_array_equal(clock(full.time_start_utc),START)
    dst=full.dst_t.to_numpy(float)
    ensure(np.isfinite(dst).all(),"nonfinite observed Dst")
    last=np.maximum.accumulate(np.where(dst<=-50,np.arange(len(dst)),-1))
    ready=(T-last[T]>=24)
    np.testing.assert_array_equal(ready,full.quiet_24h_eligible.to_numpy()[T])
    t=T[ready]
    first=np.zeros(len(t),int)
    for h in (1,2,3):
        first[(first==0)&(dst[t+h]<=-50)]=h
    np.testing.assert_array_equal(np.bincount(first),[14921,50,50,49])
    events=t[first>0]+first[first>0]
    ensure(len(np.unique(events))==50 and len(t)==15070,"event or sample base")
    pred={}
    path=ROOT/"model/final_test/predictions_test.csv.gz"
    for f in pd.read_csv(path,chunksize=len(T),float_precision="round_trip"):
        key=(f.model.iloc[0],int(f.seed.iloc[0]))
        ensure(f.model.nunique()==f.seed.nunique()==1 and key not in pred,"misaligned forecast series")
        np.testing.assert_array_equal(clock(f.time_utc),START[T])
        np.testing.assert_array_equal(f[["obs_t","obs_h1","obs_h2","obs_h3"]],dst[T[:,None]+np.arange(4)])
        pred[key]=f[["pred_h1","pred_h2","pred_h3"]].to_numpy(float)[ready]
    ensure(set(pred)=={(m,s) for m in MODELS for s in SEEDS},"seed coverage")
    forecast={m:np.mean([pred[m,s] for s in SEEDS],axis=0) for m in MODELS}
    ensure(all(np.isfinite(v).all() for v in forecast.values()),"invalid forecast")
    return t//168,first,forecast


def estimates(score,y,block,weights):
    # Take one threshold per positive observation, ties included. Precision at
    # each observed positive is a ratio of upper-tail counts. AP averages it.
    level=score[y]
    def above(a):
        return len(a)-np.searchsorted(np.sort(a),level,side="left")
    ap=np.mean(above(level)/above(score))
    neg=np.sort(score[~y])
    auc=np.mean(np.searchsorted(neg,level,"left")+np.searchsorted(neg,level,"right"))/(2*len(neg))
    counts=np.array([above(score[block==b]) for b in range(105)],float)
    hits=np.array([above(score[(block==b)&y]) for b in range(105)],float)
    samples=np.empty(len(weights))
    for start in range(0,len(weights),250):
        w=weights[start:start+250]
        # The same week multiplicities apply to numerator, denominator and
        # positive example weights in both models. Empty thresholds carry zero.
        top=np.einsum("ij,jk->ik",w,hits,optimize=False)
        total=np.einsum("ij,jk->ik",w,counts,optimize=False)
        copies=w[:,block[y]]
        ensure((copies.sum(axis=1)>0).all(),"empty positive resample")
        samples[start:start+len(w)]=(copies*top/np.maximum(1,total)).sum(axis=1)/copies.sum(axis=1)
    return ap,auc,samples


def run():
    meta=json.loads((D/"provenance.json").read_bytes())
    for name,sha in meta["source_sha256"].items():
        f=(ROOT/name).resolve()
        ensure(ROOT in f.parents and hashlib.sha256(f.read_bytes()).hexdigest()==sha,"input fingerprint")
    draws=np.random.default_rng(20261223).integers(0,105,size=(5000,105))
    ensure(hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()==meta["draws_le_int64_sha256"],"calendar")
    weights=np.array([np.bincount(row,minlength=105) for row in draws],float)
    block,first,forecasts=inputs()
    scores,cuts,paired=[pd.read_csv(D/(name+".csv")).set_index(["score",col],verify_integrity=True)
                        for name,col in (("metrics","model"),("threshold","model"),("contrasts","reference"))]
    ensure((len(scores),len(cuts),len(paired))==(18,18,16),"coverage")
    for tag,start in (("S23",1),("S123",0)):
        y=first>start
        ensure(y.sum()==(99 if start else 149) and (y[first==1]==(not start)).all(),"H1 retention")
        ap,boot={},{}
        for m,x in forecasts.items():
            v=-x[:,start:].min(axis=1)
            ap[m],auc,boot[m]=estimates(v,y,block,weights)
            r=scores.loc[(tag,m)]
            _,freq=np.unique(v,return_counts=True)
            np.testing.assert_allclose(r.to_numpy(float),
                [len(y),y.sum(),(~y).sum(),y.mean(),ap[m],auc,len(freq),(freq>1).sum(),max(freq),len(set(v[y]))],
                atol=1e-12,rtol=0)
            triggered=v>=50
            bins=np.bincount(first[triggered],minlength=4)
            np.testing.assert_array_equal(cuts.loc[(tag,m)].to_numpy(),[len(y),50,triggered.sum(),*bins])
            if m==DYN:
                print(tag,"n",len(y),"positives",y.sum(),"negatives",(~y).sum(),
                      "H1 retained as negatives" if start else "H1 positives",int((first==1).sum()),
                      "S>=50 no/1/2/3",*bins,"AP %.9f AUROC %.9f"%(ap[m],auc))
        for m in MODELS[:-1]:
            row=paired.loc[(tag,m)]
            ensure(row.model==DYN,"direction")
            ci=np.quantile(boot[DYN]-boot[m],[.025,.975])
            np.testing.assert_allclose(row.drop("model").to_numpy(float),
                [len(y),y.sum(),ap[DYN],ap[m],ap[DYN]-ap[m],*ci,7,105,20261223,5000,5000,0],atol=1e-12,rtol=0)
            if m=="gnn_identity":
                print(tag,"AP dynamic minus identity %.9f [%.9f, %.9f]"%(ap[DYN]-ap[m],*ci))
    print("PASS 18 scores, 18 threshold decompositions, 16 paired 5000-draw intervals from hourly forecasts")


if __name__=="__main__":
    run()
