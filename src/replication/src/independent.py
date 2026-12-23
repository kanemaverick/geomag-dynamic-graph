"""Independent timeline, matching, support, contrast and cluster interval checks."""
from __future__ import annotations
import csv
from datetime import datetime,timedelta
import calendar
import sys
import os
from pathlib import Path
import json
import gzip
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np

OUT=Path("replication_results")


def rebuild(path,start,end):
    origin=datetime(start,1,1)
    n=(datetime(end,1,1)-origin).days*1440
    transitions=[]
    with path.open() as f:
        for row in list(csv.reader(f))[1:]:
            if not start-1<=int(row[0][:4])<=end:
                continue
            x=datetime.strptime(row[0],"%Y/%m/%d-%H:%M:%S")
            t=int((x-origin).total_seconds()/60)
            transitions.append((t,int(row[1]),int(row[2]),"*" in "".join(row)))
    # Work from original chronology in the local interval, with two years of padding.
    assert not any(missing for t,p,f,missing in transitions if -200<=t<=n+200)
    active=np.full(n+400,-1,np.int8)
    eligible=[]
    previous2=None
    for i,(t,p,flag,bad) in enumerate(transitions[:-1]):
        stop=transitions[i+1][0]
        assert stop>t
        lo=max(t,-200)
        hi=min(stop,n+200)
        if lo<hi and not bad:
            active[lo+200:hi+200]=int(p==2)
        if p!=2:
            continue
        if 0<=t<n and not flag and transitions[i-1][1]==1 and (t-previous2)>=180:
            eligible.append(t)
        previous2=t
    assert active.min()==0
    def ok(t):
        # Slots ending by e−60 through e+80. Last slot number is 1-based.
        a=(t-60)//5
        b=(t+80)//5
        return a>=13 and b<=n//5
    options={}
    for t in eligible:
        if not ok(t):
            continue
        stamp=origin+timedelta(minutes=t)
        choices=[]
        for day in range(1,calendar.monthrange(stamp.year,stamp.month)[1]+1):
            c=t+(day-stamp.day)*1440
            if c==t or not ok(c):
                continue
            if not np.any(active[200+c-90:200+c+91]):
                choices.append(c)
        options[t]=choices
    blocked=np.zeros(n,dtype=bool)
    result={}
    for t in sorted(options,key=lambda t:(len(options[t]),t)):
        available=[c for c in options[t] if not blocked[c]]
        if not available:
            continue
        selected=min(available,key=lambda c:(abs(t-c),c))
        result[t]=selected
        blocked[max(0,selected-179):selected+180]=True
    return np.array(sorted(result.items())),len(eligible)


def ci(x,ids):
    unique,inv=np.unique(ids,return_inverse=True)
    total=np.bincount(inv,weights=x)
    size=np.bincount(inv)
    rng=np.random.default_rng(20261223)
    out=[]
    for _ in range(5000):
        indices=rng.choice(len(unique),len(unique),replace=True)
        out.append(total[indices].sum()/size[indices].sum())
    return np.quantile(out,[0.025,0.975])


def validate(path,name,start,stop):
    pair2,total=rebuild(path,start,stop)
    period=f"{start}-{stop-1}"
    with np.load(OUT/(name+".npz"),allow_pickle=False) as f:
        pair=f["pairs"]
        den=f["den"]
        counts=f["stations"]
        edges=f["links"]
    np.testing.assert_array_equal(pair,pair2)
    # A paired record must meet all 29 times, both arms, both signals and all regions.
    selected=(np.min(counts,axis=(1,2,3,4))>=10)&(np.min(den,axis=(1,2,3,4))>0)
    starts=pair[selected,0]
    days=starts//1440
    origin=datetime(start,1,1)
    months=[(origin+timedelta(days=int(d))).strftime("%Y-%m") for d in days]
    with (OUT/"effects.csv").open() as f:
        rows=[row for row in csv.DictReader(f) if row["year"]=="all" and row["period"]==period]
    with gzip.open(OUT/"event_did_pp.csv.gz","rt") as f:
        saved=[r for r in csv.DictReader(f) if r["period"]==period]
    assert len(saved)==selected.sum()
    info=dict(period=period,isolated_events=total,matched=len(pair),selected=len(days),days=len(set(days)),
              months=len(set(months)),all_controls_rebuilt=True,both_cluster_schemes=True)
    for w,idx in [("pre",[9,10,11]),("strict_post",[26,27,28])]:
        for h,th in enumerate(("0.6","0.7","0.8")):
            part={}
            for j,r in enumerate(("all","night","day")):
                # Recompute time-point effects first and subtract their baseline.
                y=edges[selected,:,:,0,j,h]/den[selected,:,:,0,j]
                delta=y[:,0]-y[:,1]
                part[r]=(np.mean(delta[:,idx],axis=1)-np.mean(delta[:,1:6],axis=1))*100
            part["night_minus_day"]=part["night"]-part["day"]
            for r,val in part.items():
                row=next(z for z in rows if z["window"]==w and z["threshold"]==th and z["region"]==r)
                np.testing.assert_allclose(float(row["estimate_pp"]),val.mean(),atol=1e-12,rtol=0.)
                key=f"{w}_{r}_r{th[-1]}"
                np.testing.assert_allclose(val,[float(rec[key]) for rec in saved],atol=1e-10,rtol=0.)
                if r=="night_minus_day" and th=="0.7":
                    for kind,ids in (("day",days),("month",months)):
                        interval=ci(val,ids)
                        np.testing.assert_allclose(interval,[float(row[kind+"_low_pp"]),float(row[kind+"_high_pp"])],
                                                   atol=1e-11,rtol=0.)
                    info[w+"_pp"]=float(val.mean())
    if name=="discovery":
        with (Path("polar5_results")/"sector_difference.csv").open() as f:
            records=[r for r in csv.DictReader(f) if r["signal"]=="dN" and r["window"] in ("pre","strict_post")]
        for z in records:
            r=next(v for v in rows if v["region"]=="night_minus_day" and v["window"]==z["window"]
                   and v["threshold"]==z["threshold"])
            np.testing.assert_allclose([float(r[k]) for k in ("estimate_pp","day_low_pp","day_high_pp")],
                [float(z[k])*100 for k in ("night_minus_day","low","high")],atol=1e-9,rtol=0.)
        info["original_rows_reproduced"]=len(records)
    return info


if __name__=="__main__":
    results=[validate(Path(sys.argv[1]),*args) for args in (("early",1997,2005),("discovery",2006,2009))]
    print(results)
    (OUT/"independent_checks.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
