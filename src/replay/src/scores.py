"""2005 release-time score. No catalog or future support is used for scoring."""
from __future__ import annotations
import sys
import os
from pathlib import Path
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
sys.path.insert(0,str(Path(__file__).resolve().parent/"frozen"))
import numpy as np
import netCDF4 as nc
import time
import csv
import gzip
import platform
from y2005 import OUT, check, report, label, LAG, LIMIT, write_rows
from network import metrics, groups, BLOCK, HOURLY
from catalog import digest
from bas import read_month, verify_time_indices, station_keys
from five import verify_month
from check_results import direct_nets

NC_SHA="334a5ab113c27a3417155ae2702b60c07a87e5da6aaae89dea9864ba5d72aae1"
RECENT=np.array([-2,-1,0])
REFERENCE=np.arange(-10,-5)
REQUIRED=np.r_[REFERENCE,RECENT]
SLOTS=LIMIT//5
T=np.arange(SLOTS,dtype=np.int64)*5
LEGAL=(T>=115)&(T+15<LIMIT)


def load_year():
    raw=Path("raw/Shore-ds07.nc")
    hourly=Path("processed/polar.npz")
    check(digest(raw)==NC_SHA and digest(hourly)==HOURLY,"input checksum")
    with np.load(hourly,allow_pickle=False) as f:
        mask=(f["time"].astype("datetime64[Y]")==np.datetime64("2005"))
        codes,offset=f["code"],f["mlt_offset_deg"]
        counts,hN,hM=f["count"][mask],f["B"][mask,:,0],f["mlt"][mask]
    lookup={s:i for i,s in enumerate(codes)}
    N=np.full((SLOTS,len(codes)),np.nan)
    mlt=np.full_like(N,np.nan)
    history=[]
    a=0
    nc.set_chunk_cache(2*1024**2,107,0.75)
    with nc.Dataset(raw) as ds:
        for month in range(1,13):
            ym=f"2005{month:02d}"
            d=read_month(ds,ym)
            t,_,days=verify_time_indices(ym,d["times"],d["indices"])
            names,sid=station_keys(d["contrib_stations"],t,ym)
            idx=np.array([lookup.get(s,-1) for s in names])[sid]
            use=(t>=288)&(t<(days+1)*288)&(idx>=0)
            for k in ("theta","phi","r","longs"):
                use &= np.isfinite(d[k])
            at=(a+t[use]-288,idx[use])
            N[at]=-d["theta"][use]
            mlt[at]=d["longs"][use]/15
            b=a+days*288
            s=slice(a//12,b//12)
            errN,errM,valid,below=verify_month(N[a:b],mlt[a:b],counts[s],hN[s],hM[s])
            history.append(dict(month=ym,slots=b-a,valid=valid,below_hour_threshold=below,
                                hourly_n_max_err=errN,hourly_mlt_max_err=errM))
            a=b
            del d
    check(a==SLOTS and len(codes)==68,"2005 shape")
    write_rows("monthly_input.csv",history)
    return N,mlt,offset


def batch(N,mlt,offset,e):
    x=N[e[:,None]+np.arange(-13,0)]
    night,fallback=groups(e,mlt,offset)
    dx=np.diff(x,axis=1)
    den=np.empty((len(e),2,3),np.uint16)
    edge=np.empty_like(den)
    n=np.empty_like(den)
    for k,v in enumerate((dx,x[:,1:])):
        d,b,sites,active=metrics(v,night)
        den[:,k],edge[:,k],n[:,k]=d,b[...,1],sites
        if k==0:
            uses=(active&fallback).sum(1)
    v90=np.full(len(e),np.nan)
    valid=np.isfinite(dx[:,-1]).any(1)
    v90[valid]=np.nanpercentile(np.abs(dx[valid,-1]),90,axis=1,method="linear")
    return den,edge,n,v90,uses


def combine(den,edges,sites,act):
    # Eligibility depends on dN only. No N-level or event-window mask.
    ok=(sites[:,0,1:]>=10).all(1)&(den[:,0,1:]>0).all(1)
    d=np.full(len(den),np.nan)
    d[ok]=edges[ok,0,2]/den[ok,0,2]-edges[ok,0,1]/den[ok,0,1]
    s=np.full(len(d),np.nan)
    ref=np.full(len(d),np.nan)
    idx=np.arange(23,len(d))
    s[idx]=np.mean(d[idx[:,None]+RECENT],axis=1)-np.mean(d[idx[:,None]+REFERENCE],axis=1)
    ref[idx]=np.mean(act[idx[:,None]+RECENT],axis=1)
    return d,s,ref


def future_test(N,mlt,offset,s,ref):
    # Fixed calendar times plus deterministic valid and missing examples, if available.
    ix=np.arange(288,len(N)-20,288*23)
    for state in [True,False]:
        subset=np.flatnonzero(LEGAL & (np.isfinite(s)==state) & (T<LIMIT-90))
        if len(subset):
            ix=np.r_[ix,subset[[0,len(subset)//2,-1]]]
    nvalid=0
    for end in ix:
        local=N[end-23:end+10].copy()
        clock=mlt[end-23:end+10].copy()
        # Preserve the true absolute fallback time via the shifted offset.
        shifted=offset+(end-23)*5/4
        def local_score():
            d,b,n,a,_=batch(local,clock,shifted,np.arange(13,24))
            z,g,h=combine(np.pad(d,((13,0),(0,0),(0,0))),np.pad(b,((13,0),(0,0),(0,0))),
                          np.pad(n,((13,0),(0,0),(0,0))),np.r_[np.full(13,np.nan),a])
            return np.array([g[-1],h[-1]])
        before=local_score()
        np.testing.assert_allclose(before,[s[end],ref[end]],equal_nan=True,atol=1e-12,rtol=0.)
        local[23:]=99999.
        clock[23:]=12
        np.testing.assert_array_equal(before,local_score())
        nvalid+=int(np.isfinite(before[0]))
    return dict(checked=len(ix),valid=nvalid,missing=len(ix)-nvalid,max_change=0.)


def main():
    t0=time.monotonic()
    OUT.mkdir(exist_ok=True)
    N,mlt,off=load_year()
    den=np.zeros((SLOTS+1,2,3),np.uint16)
    edge=np.zeros_like(den)
    n=np.zeros_like(den)
    a=np.full(SLOTS+1,np.nan)
    fallback=np.zeros(SLOTS+1,np.uint8)
    for i in range(13,SLOTS+1,BLOCK):
        ends=np.arange(i,min(i+BLOCK,SLOTS+1))
        den[ends],edge[ends],n[ends],a[ends],fallback[ends]=batch(N,mlt,off,ends)
        if (i-13)%(BLOCK*500)==0:
            print("window",i,"of",SLOTS,flush=True)
    d,s,ref=combine(den,edge,n,a)
    s=s[:-1]
    ref=ref[:-1]
    s[~LEGAL]=np.nan
    ref[~LEGAL]=np.nan
    check(T[LEGAL][0]==115 and T[LEGAL][-1]==LIMIT-20,"year boundary")
    # Recreate threshold-0.7 cache only for independent scalar comparison.
    ends=[13,23,287,288,289,8929,16994,26283,52177,74806,95951,SLOTS-4]
    scalar=direct_nets(N,mlt,off,ends,{})
    perturbed=future_test(N,mlt,off,s,ref)
    np.savez(OUT/"cache.npz",den=den,edges=edge,sites=n,activity=a,d=d,score=s,ref=ref,fallback=fallback)
    info=dict(year=2005,nc_sha256=NC_SHA,polar_sha256=HOURLY,
              plan_sha256="bf9d9bf64f7c67cb06d1d49775a1b906c5d8aaafc1c8fc94e329967681f99f26",
              first_legal=label(T[LEGAL][0]),last_legal=label(T[LEGAL][-1]),
              legal=int(LEGAL.sum()),eligible=int(np.isfinite(s).sum()),
              missing_ref_on_score=int((np.isfinite(s)&~np.isfinite(ref)).sum()),
              scalar=scalar,perturb=perturbed,threads=1,elapsed_seconds=round(time.monotonic()-t0,2),
              python=platform.python_version(),numpy=np.__version__,netCDF4=nc.__version__)
    report("score_audit.json",info)
    print(info)


if __name__=="__main__":
    main()
