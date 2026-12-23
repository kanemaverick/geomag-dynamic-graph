"""Paired event/control contrasts with event UTC day cluster resampling."""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"
import csv
import gzip
from collections import Counter
import numpy as np
from catalog import OUT, LAG, NBOOT, SEED, dt, check, label, report, write_rows
from network import SIGNALS, REGIONS, THR

WINDOWS = {"pre":(-15,-5),"post":(5,15),"late":(20,35),"strict_post":(70,80)}
BASE = (LAG>=-55)&(LAG<=-35)
COMP = {k:(LAG>=a)&(LAG<=b) for k,(a,b) in WINDOWS.items()}
METRICS = ["event","control","event_minus_control","did"]
SUMMARY = METRICS + ["event_change","control_change"]
SIGNALS3 = (*SIGNALS,"N_minus_dN")


def density(links,den):
    return np.divide(links, den[...,None], out=np.full(links.shape,np.nan), where=den[...,None]>0)


def contrasts(x):
    """[pair,arm,lag,signal,threshold] -> [pair,lag,signal,threshold,metric]."""
    x = np.concatenate((x, (x[...,1,:]-x[...,0,:])[...,None,:]), axis=-2)
    e,c = x[:,0],x[:,1]
    de = e - e[:,BASE].mean(1,keepdims=True)
    dc = c - c[:,BASE].mean(1,keepdims=True)
    return np.stack((e,c,e-c,de-dc,de,dc),axis=-1)


def bootstrap(x,day,nboot=NBOOT):
    """Equal event weights. Sample UTC event dates uniformly, with replacement."""
    shape = x.shape[1:]
    x = x.reshape(len(day),-1)
    check(np.isfinite(x).all(), "incomplete sample")
    unique,inv = np.unique(day,return_inverse=True)
    k = len(unique)
    sizes = np.bincount(inv)
    totals = np.zeros((k,x.shape[1]))
    np.add.at(totals,inv,x)
    rng = np.random.default_rng(SEED)
    weights = np.zeros((nboot,k),np.float64)
    for a in range(0,nboot,100):
        b = min(a+100,nboot)-a
        idx = rng.integers(0,k,size=(b,k))+np.arange(b)[:,None]*k
        weights[a:a+b] = np.bincount(idx.ravel(),minlength=k*b).reshape(b,k)
    weights /= (weights@sizes)[:,None]
    ci = np.empty((2,x.shape[1]))
    for a in range(0,x.shape[1],96):
        z = weights @ totals[:,a:a+96]
        ci[:,a:a+96] = np.percentile(z,[2.5,97.5],axis=0,method="linear")
    return np.concatenate((x.mean(0)[None],ci)).reshape((3,)+shape)


def groups_for_summary(den,stations):
    # Include a pair only when both arms and signals have complete lag support.
    complete = ((stations>=10)&(den>0)).all(axis=(1,2,3))
    any_pair = (den>0).all(axis=(1,2,3))
    result = {"all":(0,complete[:,0])}
    for r in (1,2):
        result[REGIONS[r]] = (r,complete[:,0]&complete[:,r])
        result[REGIONS[r]+"_any_pair"] = (r,complete[:,0]&any_pair[:,r])
    return result


def short(x):
    return format(float(x),".12g") if np.isfinite(x) else ""


def write_windows(pairs,den,links,stations,masks,codes):
    # One row per pair-arm-lag. Bit k (little-endian) is station k in Station_order.csv.
    write_rows("station_order.csv",[dict(bit=i,code=c) for i,c in enumerate(codes)])
    header = ["id","arm","lag","last_slot_end_utc","night","mlt_fallback",
              "dN_lt10","N_lt10","dN_active","N_active"]
    for sig in SIGNALS:
        for region in REGIONS:
            header.extend([sig+"_"+region+"_"+k for k in ["stations","den","edges06","edges07","edges08"]])
    with gzip.open(OUT/"lag_counts.csv.gz","wt",encoding="ascii",newline="",compresslevel=5) as f:
        w = csv.writer(f)
        w.writerow(header)
        for i,(e,c) in enumerate(pairs):
            for a,t in enumerate((e,c)):
                for l,lag in enumerate(LAG):
                    ix = i,a,l
                    vals = np.concatenate([stations[ix][...,None],den[ix][...,None],links[ix]],axis=-1)
                    w.writerow([f"P{i+1:04d}",("event","control")[a],lag,label(((t+lag)//5)*5),
                                *[v.tobytes().hex() for v in masks[ix]],*vals.ravel().tolist()])


def export_pairs(pairs,den,stations,dens,include):
    rows=[]
    for i,(e,c) in enumerate(pairs):
        row = dict(id=f"P{i+1:04d}",event_utc=label(e),control_utc=label(c))
        for region,(r,use) in include.items():
            row["include_"+region]=int(use[i])
        for r,reg in enumerate(REGIONS):
            for s,sig in enumerate(SIGNALS):
                row[reg+"_"+sig+"_min_stations"]=int(stations[i,:,:,s,r].min())
                row[reg+"_"+sig+"_min_pairs"]=int(den[i,:,:,s,r].min())
        rows.append(row)
    write_rows("inclusion.csv",rows)
    with gzip.open(OUT/"pair_effects.csv.gz","wt",encoding="ascii",newline="",compresslevel=5) as f:
        w=csv.writer(f)
        w.writerow(["id","region","include_min10","window","threshold","signal",
                    "event_baseline","control_baseline","event_window","control_window",
                    "event_change","control_change","did","event_base_den","control_base_den",
                    "event_window_den","control_window_den"])
        for r,reg in enumerate(REGIONS):
            valid=include["all" if r==0 else reg+"_any_pair"][1]
            ix=np.flatnonzero(valid)
            d=dens[ix,:,:,:,r]
            base=d[:,:,BASE].mean(2)
            nb=den[ix,:,:,:,r][:,:,BASE].mean(2)
            for name,mask in COMP.items():
                avg=d[:,:,mask].mean(2)
                nw=den[ix,:,:,:,r][:,:,mask].mean(2)
                change=avg-base
                for j,i in enumerate(ix):
                    for h,th in enumerate(THR):
                        for s,sig in enumerate(SIGNALS):
                            z=change[j,:,s,h]
                            w.writerow([f"P{i+1:04d}",reg,int(include[reg][1][i]),name,th,sig,
                              *map(short,[*base[j,:,s,h],*avg[j,:,s,h],*z,z[0]-z[1],*nb[j,:,s],*nw[j,:,s]])])


def summaries(pairs,den,stations,dens,include):
    days=pairs[:,0]//1440
    years=np.array([dt(e).year for e in pairs[:,0]])
    curves, effects, sizes, coverage = [], [], [], []
    for reg,(r,ok) in include.items():
        for yr in ["all",2006,2007,2008]:
            use=ok.copy()
            if yr!="all":
                use &= years==yr
            if not use.any():
                continue
            counts=Counter(days[use].tolist())
            key=dict(region=reg,year=yr,n=int(use.sum()),days=len(counts))
            sizes.append(dict(**key,excluded=int((~use & ((years==yr) if yr!="all" else True)).sum()),
                              min_on_day=min(counts.values()),max_on_day=max(counts.values()),
                              days_by_size=" ".join(f"{a}={b}" for a,b in sorted(Counter(counts.values()).items()))))
            z=contrasts(dens[use,:,:,:,r,:])
            means=np.stack([z[:,mask].mean(1) for mask in COMP.values()],axis=1)
            stat=bootstrap(np.concatenate((z,means),axis=1),days[use])
            for l,lag in enumerate([*LAG,*WINDOWS]):
                iscurve=l<len(LAG)
                mask=(LAG==lag) if iscurve else COMP[lag]
                for s,sig in enumerate(SIGNALS3):
                    if s<2:
                        for a,arm in enumerate(("event","control")):
                            n=den[use,a,:,s,r][:,mask]
                            m=stations[use,a,:,s,r][:,mask]
                            coverage.append(dict(**key,epoch=lag,signal=sig,arm=arm,
                                min_den=n.min(),mean_den=short(n.mean()),max_den=n.max(),
                                mean_stations=short(m.mean()),min_stations=m.min()))
                    for h,th in enumerate(THR):
                        row=dict(**key,signal=sig,threshold=th,epoch=lag)
                        for k,name in enumerate(METRICS if iscurve else SUMMARY):
                            row[name],row[name+"_low"],row[name+"_high"]=map(short,stat[:,l,s,h,k])
                        (curves if iscurve else effects).append(row)
            print("summary",reg,yr,"pairs",key["n"],"days",key["days"],flush=True)
    write_rows("curves.csv",curves)
    write_rows("effects.csv",effects)
    write_rows("cluster_counts.csv",sizes)
    write_rows("denominators.csv",coverage)
    write_rows("day_clusters.csv",[dict(event_day=label(d*1440)[:10],**{
        reg:int(np.sum(use & (days==d))) for reg,(_,use) in include.items()}) for d in np.unique(days)])


def main():
    with np.load(OUT/"counts.npz",allow_pickle=False) as data:
        pairs,den,links,stations,masks,codes=(data[k] for k in ("pairs","den","links","stations","masks","codes"))
    check((links <= den[...,None]).all() and (np.diff(links.astype(int),axis=-1)<=0).all(), "edge counts")
    include=groups_for_summary(den,stations)
    dens=density(links,den)
    print("complete", {k:int(ok.sum()) for k,(_,ok) in include.items()},flush=True)
    summaries(pairs,den,stations,dens,include)
    export_pairs(pairs,den,stations,dens,include)
    write_windows(pairs,den,links,stations,masks,codes)
    bit=np.unpackbits(masks,axis=-1,bitorder="little",count=len(codes)).astype(bool)
    fallback=bit[:,:,:,1]
    report("quality.json",dict(min_global_stations=int(stations[...,0].min()),
            zero_denominators_by_region=(den==0).sum(axis=(0,1,2,3)).tolist(),
            lag_station_instances=int(fallback.size),mlt_estimated=int(fallback.sum()),
            active_fallback={s:int((fallback&bit[:,:,:,4+k]).sum()) for k,s in enumerate(SIGNALS)},
            main_pairs=int(include["all"][1].sum()), nboot=NBOOT,seed=SEED))
    write_rows("station_missing.csv",[dict(code=c,instances=int(np.prod(bit.shape[:3])),
        mlt_estimated=int(fallback[...,i].sum()),dN_below_ten=int(bit[:,:,:,2,i].sum()),
        N_below_ten=int(bit[:,:,:,3,i].sum()),dN_participated=int(bit[:,:,:,4,i].sum()),
        N_participated=int(bit[:,:,:,5,i].sum())) for i,c in enumerate(codes)])


if __name__=="__main__":
    main()
