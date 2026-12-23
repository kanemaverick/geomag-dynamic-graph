"""Frozen point estimand in percentage points, with paired day and month intervals."""
from __future__ import annotations
import os
import sys
from pathlib import Path
import csv
import gzip

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
sys.path.insert(0,str(Path(__file__).resolve().parent/"frozen"))
import numpy as np
from network import THR
from summary import bootstrap, groups_for_summary, BASE, COMP
from early import OUT, report, write_rows, check

PERIODS=(("early","1997-2004"),("discovery","2006-2008"))
SITES=("all","night","day","night_minus_day")
WINDOWS=("pre","strict_post")


def clocks(pairs,year):
    return np.datetime64(str(year)+"-01-01T00:00") + pairs.astype("timedelta64[m]")


def metrics(den,links):
    """Inputs restricted to common-coverage events. Signal index 0 is delta N."""
    d=den[...,0,:]
    check((d>0).all(),"undefined density")
    v=links[...,0,:,:]/d[...,None]
    diffs=[]
    for w in WINDOWS:
        diff=v[:,:,COMP[w]].mean(2)-v[:,:,BASE].mean(2)
        diffs.append(diff[:,0]-diff[:,1])
    x=np.stack(diffs,axis=1)*100
    return np.concatenate([x,(x[:,:,1,:]-x[:,:,2,:])[:,:,None,:]],axis=2)


def report_period(name,period,all_rows,filters,by_date,quality,writer):
    with np.load(OUT/(name+".npz"),allow_pickle=False) as z:
        pairs,den,links,stations,fallback=[z[k] for k in ("pairs","den","links","stations","fallback")]
    orig=groups_for_summary(den,stations)
    use=orig["night"][1]&orig["day"][1]
    check(np.array_equal(use,(stations>=10).all(axis=(1,2,3,4))),"common mask")
    check((links<=den[...,None]).all() and (np.diff(links.astype(int),axis=-1)<=0).all(),"links")
    stamps=clocks(pairs,int(period[:4]))
    yr=stamps[:,0].astype("datetime64[Y]").astype(int)+1970
    date=stamps[:,0].astype("datetime64[D]")
    month=stamps[:,0].astype("datetime64[M]")
    check((stamps[:,1].astype("datetime64[M]")==month).all() and not (yr==2005).any(),"month")
    x=metrics(den[use],links[use])
    member=np.flatnonzero(use)
    for j,i in enumerate(member):
        # Aggregate event-level effects only. No SML, magnetometer or coordinate values.
        vals={f"{w}_{site}_r{int(round(10*th))}":format(x[j,l,r,h],".13g")
              for l,w in enumerate(WINDOWS) for r,site in enumerate(SITES) for h,th in enumerate(THR)}
        writer.writerow([period,f"P{i+1:04d}",str(stamps[i,0]),str(stamps[i,1]),*vals.values()])
    days,counts=np.unique(date[use],return_counts=True)
    by_date.extend(dict(period=period,date=str(d),month=str(d)[:7],n=int(n)) for d,n in zip(days,counts))
    write_rows("included_"+name+".csv",[
        dict(id=f"P{i+1:04d}",event_utc=str(stamps[i,0]),control_utc=str(stamps[i,1]),
             include_all=int(orig["all"][1][i]),include_night=int(orig["night"][1][i]),
             include_day=int(orig["day"][1][i]),both=int(use[i]),
             min_all=int(stations[i,:,:,:,0].min()),min_night=int(stations[i,:,:,:,1].min()),
             min_day=int(stations[i,:,:,:,2].min())) for i in range(len(pairs))])
    for y in ["all",*np.unique(yr)]:
        group=np.ones(len(yr),bool) if y=="all" else yr==y
        take=group&use
        x0=x[group[use]]
        key=dict(period=period,year=y,n=int(take.sum()),days=len(np.unique(date[take])),
                 months=len(np.unique(month[take])))
        filters.append(dict(**key,matched=int(group.sum()),all_ok=int((orig["all"][1]&group).sum()),
              night_ok=int((orig["night"][1]&group).sum()),day_ok=int((orig["day"][1]&group).sum()),
              excluded=int((group&~use).sum())))
        for r,region in enumerate(SITES[:3]):
            n=den[take,:,:,0,r]
            quality.append(dict(**key,region=region,zero_den_before=int((den[group,:,:,:,r]==0).sum()),
                min_stations=int(stations[take,:,:,:,r].min()),min_den_dN=int(n.min()),
                mean_den_dN=float(n.mean()),max_den_dN=int(n.max()),
                fallback_dN_all_regions=int(fallback[take,:,:,1].sum()) if not r else "",
                active_dN_all_regions=int(stations[take,:,:,0,0].sum()) if not r else ""))
        byday=bootstrap(x0,date[take])
        bymonth=bootstrap(x0,month[take])
        np.testing.assert_array_equal(byday[0],bymonth[0])
        for w,window in enumerate(WINDOWS):
            for r,site in enumerate(SITES):
                for h,th in enumerate(THR):
                    c=byday[:,w,r,h]
                    m=bymonth[:,w,r,h]
                    primary=(name=="early" and y=="all" and window=="pre" and site=="night_minus_day" and h==1)
                    row=dict(**key,window=window,signal="dN",threshold=th,region=site,primary=int(primary),
                             estimate_pp=float(c[0]),day_low_pp=float(c[1]),day_high_pp=float(c[2]),
                             month_low_pp=float(m[1]),month_high_pp=float(m[2]))
                    all_rows.append(row)
                    if y=="all" and site=="night_minus_day" and h==1:
                        print("contrast",row,flush=True)


def main():
    rows,filters,days,q=[],[],[],[]
    with gzip.open(OUT/"event_did_pp.csv.gz","wt",encoding="ascii",newline="") as f:
        w=csv.writer(f)
        w.writerow(["period","id","event_utc","control_utc"]+
          [f"{window}_{site}_r{int(round(10*th))}" for window in WINDOWS for site in SITES for th in THR])
        for name,p in PERIODS:
            report_period(name,p,rows,filters,days,q,w)
    check(sum(r["primary"] for r in rows)==1,"one primary result")
    write_rows("effects.csv",rows)
    write_rows("coverage.csv",q)
    write_rows("counts.csv",filters)
    write_rows("event_days.csv",days)
    write_rows("event_months.csv",[dict(period=period,month=m,
        n=sum(d["n"] for d in days if d["month"]==m),days=sum(d["month"]==m for d in days))
        for _,period in PERIODS for m in sorted({d["month"] for d in days if d["period"]==period})])


if __name__=="__main__":
    main()
