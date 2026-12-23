"""Replicate the frozen network definition. Run from a workspace with raw and processed/."""
from __future__ import annotations
import os
import sys
import time
import platform
from pathlib import Path
import json
import csv

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

sys.path.insert(0,str(Path(__file__).resolve().parent/"frozen"))
import numpy as np
import netCDF4 as nc
from network import metrics, groups, BLOCK, HOURLY, FIVE, load_data
from catalog import check, LAG, digest
from bas import read_month, verify_time_indices, station_keys, MONTHS
from five import verify_month
from early import OUT, match, report, write_rows, LIMIT
from check_results import direct_nets, validate_inputs

NC_HASH = "334a5ab113c27a3417155ae2702b60c07a87e5da6aaae89dea9864ba5d72aae1"
ROOT = Path("processed")


def accumulate(N,mlt,offset,indices,start):
    q=len(indices)
    den=np.empty((q,2,3),np.uint16)
    links=np.empty((q,2,3,3),np.uint16)
    stations=np.empty((q,2,3),np.uint8)
    estimate=np.empty((q,3),np.uint8)
    for a in range(0,q,BLOCK):
        s=slice(a,a+BLOCK)
        u=indices[s]-start
        check(np.all((u>=13)&(u<=len(N))),"cross-month buffer")
        x=N[u[:,None]+np.arange(-13,0)]
        # Month buffers begin at UTC midnight and include a full previous-day margin.
        night,miss=groups(u,mlt,offset)
        estimate[s,0]=miss.sum(1)
        for k,v in enumerate((np.diff(x,axis=1),x[:,1:])):
            den[s,k],links[s,k],stations[s,k],active=metrics(v,night)
            estimate[s,1+k]=(active&miss).sum(1)
    return dict(den=den,links=links,stations=stations,fallback=estimate)


def month(ds,ym,codes):
    d=read_month(ds,ym)
    tick,_,days=verify_time_indices(ym,d["times"],d["indices"])
    names,sid=station_keys(d["contrib_stations"],tick,ym)
    lookup={s:j for j,s in enumerate(codes)}
    column=np.array([lookup.get(n,-1) for n in names])[sid]
    keep=(tick>=288)&(tick<(days+1)*288)&(column>=0)
    for k in ("r","theta","phi","longs"):
        keep &= np.isfinite(d[k])
    pts=(tick[keep]-288,column[keep])
    N=np.full((days*288,len(codes)),np.nan)
    mlt=np.full_like(N,np.nan)
    N[pts]=-d["theta"][keep]
    mlt[pts]=d["longs"][keep]/15
    return N,mlt


def window_grid(pairs,max_minutes):
    end=(pairs[:,:,None]+LAG)//5
    check((end*5<=pairs[:,:,None]+LAG).all() and ((end+1)*5>pairs[:,:,None]+LAG).all(),"floor")
    check(end.min()>=13 and end.max()*5<=max_minutes,"sample boundary")
    gap=end[:,:,LAG==70].squeeze(-1)*5 -65-pairs
    check((gap>0).all() and gap.max()<=5,"strict post geometry")
    unique,inv=np.unique(end.ravel(),return_inverse=True)
    return unique,inv,end.shape


def save(name,pairs,parts,inv,shape):
    full={k:np.concatenate([p[k] for p in parts],axis=0) for k in parts[0]}
    arrays={k:v[inv].reshape(*shape,*v.shape[1:]) for k,v in full.items()}
    np.savez(OUT/(name+".npz"),pairs=pairs,**arrays)
    return arrays


def discovery():
    # Only read the sealed comparison period. Recompute every unique window.
    with np.load(Path("polar5_results/counts.npz"),allow_pickle=False) as old:
        pairs=old["pairs"]
        N,mlt,off,_=load_data(ROOT)
        unique,inv,shape=window_grid(pairs,len(N)*5)
        part=accumulate(N,mlt,off,unique,0)
        data=save("discovery",pairs,[part],inv,shape)
        for k in ("den","links","stations"):
            np.testing.assert_array_equal(data[k],old[k])
        ok=(data["stations"]>=10).all(axis=(1,2,3,4))
        check(int(ok.sum())==1224,"discovery common sample")
        print("discovery exact match",int(ok.sum()),flush=True)
        return int(len(unique))


def replay(path):
    pairs=match(path)
    validate_inputs(path,pairs,np.datetime64("1997-01-01T00:00"),np.datetime64("2005-01-01T00:00"))
    unique,inv,shape=window_grid(pairs,LIMIT)
    nc_file=Path("raw/Shore-ds07.nc")
    check(digest(nc_file)==NC_HASH and digest(ROOT/"polar.npz")==HOURLY,"file hash")
    with np.load(ROOT/"polar.npz",allow_pickle=False) as h:
        codes=h["code"]
        offset=h["mlt_offset_deg"]
        count=h["count"][:70128].copy()
        hN=h["B"][:70128,:,0].copy()
        hMLT=h["mlt"][:70128].copy()
    nc.set_chunk_cache(2*1024**2,107,0.75)
    i=0
    prevN=prevM=np.full((288,len(codes)),np.nan)
    parts,audit,checks=[],[],[]
    with nc.Dataset(nc_file) as ds:
        for ym in MONTHS[:96]:
            N,m=month(ds,ym,codes)
            j=i+len(N)
            s=slice(i//12,j//12)
            errN,errM,valid,below=verify_month(N,m,count[s],hN[s],hMLT[s])
            # Only intervals ending after i and by j. Never use the BAS duplicated margins.
            u=unique[(unique>i)&(unique<=j)]
            X=np.concatenate([prevN,N])
            M=np.concatenate([prevM,m])
            z=accumulate(X,M,offset,u,i-288)
            parts.append(z)
            if ym.endswith("03") or ym in ("199701","200412"):
                ids=[0,len(u)//2,len(u)-1]
                cases={k:(z["den"][v],z["links"][v],z["stations"][v]) for k,v in enumerate(ids)}
                probes=list(u[ids]-i+288)
                if i:
                    probes.append(291) # first 15 minutes of month, needs preceding month
                checks.append(dict(month=ym,**direct_nets(X,M,offset,probes,cases)))
            audit.append(dict(ym=ym,slots=len(N),valid_station_slots=valid,below_hour_threshold=below,
                              max_N_error=errN,max_MLT_error=errM,unique_windows=len(u)))
            prevN,prevM=N[-288:].copy(),m[-288:].copy()
            i=j
            if ym.endswith("12"):
                print(ym,"processed slots",i,"of",LIMIT//5,flush=True)
    check(i*5==LIMIT and sum(r["unique_windows"] for r in audit)==len(unique),"time coverage")
    write_rows("monthly_input.csv",audit)
    write_rows("scalar_checks.csv",checks)
    save("early",pairs,parts,inv,shape)
    return int(len(unique))


def main(catalog):
    OUT.mkdir(exist_ok=True)
    t=time.monotonic()
    n=replay(catalog)
    m=discovery()
    meta=dict(nc_sha256=NC_HASH,polar_sha256=HOURLY,polar5_sha256=FIVE,early_windows=n,discovery_windows=m,
              elapsed_seconds=round(time.monotonic()-t,3),discovery_all_counts_exact=True,
              python=platform.python_version(),numpy=np.__version__,netCDF4=nc.__version__,threads=1,
              plan_sha256="31aa8d2c21ffe099d5fb46566ffd46f50cb5c3581627dccd4613491f8fcbe2e5")
    try:
        import psutil
        meta["peak_working_set_bytes"]=int(psutil.Process().memory_info().peak_wset)
    except (ImportError,AttributeError):
        pass
    report("environment.json",meta)
    print(meta,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
