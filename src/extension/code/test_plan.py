"""Unit and integration guards before scoring, no optimization or test-based configuration."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from src.train import configure_resources
from src.dataset import build_batch_adjacency,compute_dynamic_corr_adj_batch
from experiment import cfg_for,MAIN,read_data,fit_stats,build,segment
from infer import graph_summary,EXT
from score import labels,expected_ix,OLD
from alarms import calendar,verify
from blocks import layout,resampled_rmse,contrast

configure_resources(2)


def test_real_events_and_censoring():
    for case,total,eligible in [("full_2324",(50,17),(50,17)),("year_2025",(33,7),(32,6))]:
        t,y,prev=labels(case)
        ix=expected_ix(y)
        for q,n,k in zip([-50,-100],total,eligible):
            c=calendar(y,prev,t,ix,q)
            assert len(c["events"])==n and len(c["left"])==n-k
            pers=np.repeat(y[ix,None],3,axis=1)
            w,l=verify(pers,c,"pre_upto_3h",True)
            assert w["n_eligible"]==k and w["n_complete"]==k and w["misses_eligible"]==k
            assert w["n_events_confirmed_within_segment"]==k and w["misses_all"]==n
            assert len(l)==n and np.isnan(w["far"]) and w["hits"]==0


def test_no_time_compression():
    t,y,prev=labels("year_2025")
    y[150]=np.nan
    ix=expected_ix(y)
    assert not np.isin([147,148,149,150],ix).any() and 151 in ix
    plan,meta=layout(t[ix],n_boot=32)
    assert len(meta)==2
    for s,l in plan:
        assert np.all(ix[s+l-1]-ix[s]==l-1)


def test_full_year_boundary_and_bootstrap_values():
    t,y,_=labels("full_2324")
    ix=expected_ix(y)
    plan,meta=layout(t[ix],n_boot=12)
    assert [m["n"] for m in meta]==[8701,8781]
    for starts,l in plan:
        year=t[ix].astype("datetime64[Y]")
        assert np.all(year[starts+l-1]==year[starts])
    d=y[ix,None]-y[ix[:,None]+np.arange(1,4)]
    vals=resampled_rmse(d,plan)
    for i in (0,11):
        use=np.concatenate([(s[i,:,None]+np.arange(l)).reshape(-1) for s,l in plan])
        np.testing.assert_allclose(np.sqrt(np.mean(d[use]**2,axis=0)),vals[1][i,:3])
    assert all(r["lo95"]==r["hi95"]==0 for r in contrast(vals,vals))


def test_real_edge_mechanism():
    # Use the actual step window as a check of signed support, without Dst.
    with np.load(MAIN,allow_pickle=False) as z:
        j=np.searchsorted(z["time"],np.datetime64("2024-05-10T18"))
        b=z["B"][j-12:j+1].copy()
    d=np.diff(np.sqrt(b[:,:,0]**2+b[:,:,1]**2),axis=0).astype("f4")
    hw=torch.from_numpy(d[None])
    args=("dynamic_obs",hw,torch.empty(0),torch.tensor([j]))
    a,ma=build_batch_adjacency(*args,cfg_for("gnn_absolute")[1])
    s,ms=build_batch_adjacency(*args,cfg_for("gnn_signed")[1])
    raw,_=compute_dynamic_corr_adj_batch(hw,threshold_mode="signed")
    valid=np.isfinite(d).sum(0)>=10
    np.testing.assert_array_equal(ms[0].numpy(),valid)
    assert torch.equal(a,s.abs()) and torch.equal(ma,ms) and (s<0).any()
    r=raw[0].numpy()+np.diag(valid.astype("f4"))
    deg=abs(r).sum(1)
    inv=np.zeros_like(deg)
    inv[valid]=1/np.sqrt(deg[valid])
    np.testing.assert_allclose(inv[:,None]*r*inv[None,:],s[0].numpy(),rtol=1e-5)
    for i,j in zip(*np.triu_indices(68,k=1)):
        pair=d[:,[i,j]].astype("f8")
        kept=pair[np.isfinite(pair).all(1)]
        if len(kept)<10 or np.min(kept.std(axis=0))==0:
            assert r[i,j]==0
        else:
            rho=np.float32(np.corrcoef(kept.T)[0,1])
            assert abs(r[i,j]-(rho if abs(rho)>=np.float32(.7) else 0))<1e-6


def test_hourly_graph_diagnostics():
    with np.load(EXT,allow_pickle=False) as z:
        b=z["B"]
        ix=expected_ix(z["dst"])
    h=np.sqrt(b[:,:,0]**2+b[:,:,1]**2)
    d=np.diff(h,axis=0,prepend=np.nan).astype("f4")
    fake_data=SimpleNamespace(split_indices={"test":ix},dh_series=d)
    diag=graph_summary(fake_data,torch.device("cpu"))
    ref=pd.read_csv("../extdata/reports/hourly_coverage.csv").iloc[ix]
    np.testing.assert_array_equal(diag[:,1:4],ref[["common_pairs","valid_pairs","positive_edges"]].to_numpy())


def test_real_compacted_vs_source():
    from src.dataset import prepare_dataset
    from experiment import CFG
    r=read_data(MAIN,start="2021-11-01T00",end="2023-01-31T23")
    cut=np.searchsorted(r["time"],np.datetime64(CFG.val_start))
    norm=fit_stats(segment(r,slice(0,cut)))
    compact=build(r,norm)
    original=prepare_dataset(r,{},CFG)
    for key in ("dh_series","global_features","node_features","static_geo_adj"):
        np.testing.assert_array_equal(getattr(compact,key),getattr(original,key))


def test_against_frozen_alerts():
    t,y,prev=labels("full_2324")
    ix=expected_ix(y)
    p=pd.read_csv(OLD/"predictions_test.csv.gz",dtype={"model":"category"})
    refs=pd.read_csv(OLD/"warning_audit_frozen_24h_summary.csv")
    cool=pd.read_csv(OLD/"warning_at_risk_3h_cooldown_summary.csv")
    for model,g in p.groupby("model",observed=True):
        cells=g.groupby("time_utc",sort=True)[["pred_h1","pred_h2","pred_h3"]].mean().to_numpy(dtype="f4")
        for q in [-50,-100]:
            c=calendar(y,prev,t,ix,q)
            for mode in ["pre_1h","pre_upto_3h","risk_3h"]:
                w,l=verify(cells,c,mode,True)
                ref=cool[cool.seed_basis.str.startswith("ensemble")] if mode=="risk_3h" else refs[refs["mode"]==mode]
                a=ref[(ref.model==model)&(ref.threshold_nT==q)].iloc[0]
                for key in ["hits","false_alarms","lead_1h","lead_2h","lead_3h"]:
                    assert w[key]==a[key]
                assert w["misses_all"]==a.misses and len(l)==a.n_events+a.false_alarms
