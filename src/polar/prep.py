"""BAS v2.0 pre-EOF records. Frozen 1997-2004 training moments, isolated splits."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from src.config import ExperimentConfig
from src.dataset import build_static_qd_base

CFG=ExperimentConfig()
SEEDS=CFG.test_seeds
STATIC=("codes","mlat","mlt_offset_deg")
GLOBAL=("index","bz","speed","density","pressure")
SCALE={"dst":1., "ae":10.}
DATA=Path("../processed/polar.npz")
OUT=Path("outputs")
CKPT=OUT/"weights"
DATASHA="630759f6022bf39c92106fdea237db66a608a2585194594e4459f5ee584c4af2"
PLANSHA="afb486b8f91b324b62feb8d1c19ec86bcfedb7e2d31c11a0f20610a4d6ad1806"
START=np.datetime64("1997-01-01T00","h")
V,T,END=70128,78888,105192
EXCLUDE=set("ABK DIK CCS TIK CWE PBK BRW CMO YKC FCC GWR PBQ SNK NAQ LRV HER HON KAK SJG".split())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)


def read(target,lo,hi,path=DATA):
    # Select fields explicitly. No other index, AU or AL.
    assert target in SCALE and sha(path)==DATASHA
    with np.load(path,allow_pickle=False) as z:
        t=z["time"]
        assert np.array_equal(t,START+np.arange(END)) and t.dtype=="datetime64[h]"
        assert t[V]==np.datetime64(CFG.val_start) and t[T]==np.datetime64(CFG.test_start)
        raw={k:z[k] for k in STATIC}
        assert np.array_equal(raw["codes"],z["code"]) and len(set(raw["codes"]))==68
        assert not EXCLUDE.intersection(raw["codes"])
        assert all(np.isfinite(raw[k]).all() for k in STATIC[1:])
        raw["time"]=t[lo:hi]
        for k in ("B","mlt",*GLOBAL):
            raw[k]=z[target if k=="index" else k][lo:hi].copy()
        count=z["count"][lo:hi]
        assert raw["B"].shape==(hi-lo,68,3)
        assert np.array_equal(np.isfinite(raw["mlt"]),count>=8)
        for i in range(3):
            assert np.array_equal(np.isfinite(raw["B"][:,:,i]),count>=8)
    return raw


def segment(raw,lo,hi):
    return {k:v if k in STATIC else v[lo:hi] for k,v in raw.items()}


def channel(raw, i):
    b = raw["B"]
    x = b[:,:,i].astype(np.float64, copy=False) if i < 3 else np.sqrt(b[:,:,0]**2 + b[:,:,1]**2)
    d = np.diff(x, axis=0, prepend=np.nan).astype(np.float32)
    med = pd.DataFrame(x).rolling(48, min_periods=6).median().to_numpy()
    return (x-med).astype(np.float32), d


def globals_raw(raw):
    index,bz,v,n,p = [raw[k].astype(np.float32) for k in GLOBAL]
    bs = np.maximum(0., -bz)
    return [index,np.diff(index,prepend=np.float32(np.nan)),bz,v,n,p,bs,v*bs*1e-3,np.sqrt(np.maximum(0.,p))]


def stats(x):
    finite = x[np.isfinite(x)]
    if not len(finite):
        return [0.,1.]
    s = float(finite.std())
    return [float(finite.mean()), s if s > 1e-6 else 1.]


def fit_stats(train):
    node = [None] * 8
    for i,(a,d) in enumerate(((0,3),(1,4),(2,5),(6,7))):
        anom, diff = channel(train, i)
        node[a],node[d] = stats(anom),stats(diff)
        del anom,diff
    return {"node":node,"global":[stats(x) for x in globals_raw(train)]}


def features(raw, norm):
    def z(x, ms):
        return np.where(np.isfinite(x),np.clip((x-ms[0])/ms[1],-25.,25.),0.).astype(np.float32)
    node = [None]*8
    for i,(a,d) in enumerate(((0,3),(1,4),(2,5),(6,7))):
        anom, diff = channel(raw, i)
        if i==0:
            dn = diff
        node[a],node[d] = z(anom,norm["node"][a]),z(diff,norm["node"][d])
    valid = np.isfinite(raw["B"]).all(axis=2).astype(np.float32)
    mlat = np.broadcast_to(raw["mlat"].astype(np.float32)[None,:]/90., valid.shape)
    ut = raw["time"].astype("int64") % 24 + 0.5
    fallback = (ut[:,None]+raw["mlt_offset_deg"][None,:]/15.)%24
    angle = np.where(np.isfinite(raw["mlt"]),raw["mlt"],fallback) * (np.pi/12.)
    node += [valid,mlat,np.sin(angle).astype("f4"),np.cos(angle).astype("f4")]
    glob = [z(x,ms) for x,ms in zip(globals_raw(raw), norm["global"])]
    glob += [np.isfinite(raw[k]).astype(np.float32) for k in GLOBAL]
    return np.stack(node,-1), np.stack(glob,-1), dn



def indices(x,lo,hi,labels=True):
    ii=np.arange(lo+59,hi-3)
    offsets=np.arange(4 if labels else 1)
    return ii[np.isfinite(x[ii[:,None]+offsets]).all(1)]


def build(raw,norm,scale,split,origin=0):
    n=len(raw["time"])
    a=np.empty((n,68,12),np.float32)
    g=np.empty((n,14),np.float32)
    d=np.empty((n,68),np.float32)
    # Reinitialise differences and rolling medians at every split.
    splits={}
    for name,(lo,hi) in split.items():
        splits[name]=indices(raw["index"],lo,hi)
        assert len(splits[name])>0 and splits[name][0]-59>=lo and splits[name][-1]+3<hi
        for i in range(lo,hi,2400):
            begin=max(i-59,lo)
            end=min(i+2400,hi)
            block=features(segment(raw,begin,end),norm)
            for output,x in zip([a,g,d],block):
                output[i:end]=x[i-begin:]
            del block
    assert np.isfinite(g).all() and np.isfinite(a).all()
    return SimpleNamespace(time=raw["time"],node_features=a,global_features=g,dn_series=d,
        static_qd_adj=build_static_qd_base(raw["mlat"],raw["mlt_offset_deg"],CFG.qd_length_scale_km),
        split_indices=splits,index=(raw["index"]/scale).astype("f4"),origin=origin)


def guard_features(raw,norm,data,t):
    # Modify every time-varying input after t, not the observed history or frozen parameters.
    probe={k:v.copy() for k,v in segment(raw,t-59,t+4).items()}
    after=slice(60,None)
    for k in ("B","mlt",*GLOBAL):
        probe[k][after]=np.nan_to_num(probe[k][after])+12345.
    for x,y in zip(features(probe,norm),[data.node_features,data.global_features,data.dn_series]):
        np.testing.assert_array_equal(x[48:60],y[t-11:t+1])


def path_for(target,model,seed):
    return CKPT/f"{target}_{model}_{seed}.npz"
