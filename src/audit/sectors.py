#!/usr/bin/env python3
"""Independent event-level replay. Reads derived CSVs only. No fitting or network."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import argparse
import calendar
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BAS="basdata/"
REP="replication/"
DISC="polar5/"
PERIODS=("1997-2004","2006-2008")
WINDOWS=("pre","strict_post")
REGIONS=("all","night","day","night_minus_day")
THR=(6,7,8)
B=5000
SEED=20261223


def ok(test,what):
    if not test:
        raise ValueError(what)


def compare(a,b,what,tol=0.):
    a,b=np.asarray(a),np.asarray(b)
    ok(a.shape==b.shape,what+" shape")
    if a.dtype.kind in "biuf":
        ok(np.allclose(a,b,atol=tol,rtol=0),what)
    else:
        ok(np.array_equal(a,b),what)


def js(name):
    return json.loads((ROOT/name).read_bytes())


def csv(name,**args):
    return pd.read_csv(ROOT/name,**args)


def basdata():
    f=csv(BAS+"station_coverage.csv")
    compare(len(f),f.code.nunique(),"unique BAS codes")
    avoid=set("ABK BRW CCS CMO DIK FCC LRV NAQ PBK PBQ TIK YKC HER HON KAK SJG".split())
    train=[str(y) for y in range(1997,2005)]
    compare(f[train].sum(axis=1),f.train_hours,"training-hour sum")
    compare(f["2005"],f.val_hours,"validation-hour sum")
    compare(f[["2006","2007","2008"]].sum(axis=1),f.test_hours,"test-hour sum")
    pool=f[~f.code.isin(avoid)&(f.train_hours>0)].sort_values(["train_hours","code"],ascending=[False,True])
    sites=pool.iloc[:68]
    compare(sites.code,f[f.status=="selected"].sort_values("rank").code,"frozen rank")
    compare(sites.code,csv(DISC+"station_order.csv").sort_values("bit").code,"polar5 site order")
    table=csv(BAS+"split_coverage.csv").set_index("period")
    years=train+["2005","2006","2007","2008"]
    for period,cols in [("train",train),("val",["2005"]),("test",years[-3:])]+[(y,[y]) for y in years]:
        info=table.loc[period]
        hours=sum((365+calendar.isleap(int(y)))*24 for y in cols)
        values=sites[cols].sum(axis=1)
        hist=info[[f"slots_{i}" for i in range(13)]].to_numpy(float)
        compare([hours,hours*68,values.sum(),values.sum(),(values>0).sum()],
                [info.hours,hist.sum(),hist[8:].sum(),info.station_hours,info.stations_ever],period)
        compare(values.sum()/hours/68,info.coverage,"station-hour coverage",1e-12)
    months=csv(BAS+"bas_monthly.csv")
    days=pd.date_range("1997-01","2008-12",freq="MS")
    compare(months.month,days.strftime("%Y%m").astype(int),"monthly UTC")
    compare(months.distinct_slots,days.days_in_month*288,"five-minute slots")
    compare(months.padded_rows,months.prior_rows+months.month_rows+months.following_rows,"trim adjacent days")
    same=months.first_overlap_sha256.values[1:]==months.last_overlap_sha256.values[:-1]
    drift=csv(BAS+"different_overlaps.csv")
    compare(months.month.values[1:][~same],drift.right,"BAS overlap dates")
    ok((drift[["changed_cell","changed_triplet"]].values==0).all(),"neighbor mismatch")
    early=csv(REP+"monthly_input.csv")
    compare(early.ym,months.month[:96],"early month labels")
    compare(early.slots,months.distinct_slots[:96],"early slot coverage")
    for tag,detail in [("train",early.valid_station_slots.sum()),("test",js(BAS+"interface5.json")["valid_slots"])]:
        compare(sum(i*table.loc[tag,f"slots_{i}"] for i in range(13)),detail,"BAS five-minute total")
    omni=csv(BAS+"omni_yearly.csv")
    compare(omni.hours,table.loc[years].hours,"OMNI years")
    ok((omni.dst_missing==0).all(),"OMNI Dst")
    env=js(REP+"environment.json")
    pc=js(DISC+"environment.json")
    ok(js(BAS+"bas_source.json")["nc_sha256"]==env["nc_sha256"],"BAS archive chain")
    ok(js(BAS+"interface.json")["sha256"]==pc["hourly_sha256"]==env["polar_sha256"],"BAS hourly chain")
    ok(js(BAS+"interface5.json")["sha256"]==pc["five_sha256"]==env["polar5_sha256"],"BAS 5-min chain")
    catalogs=[js(n+"catalog.json") for n in [REP,DISC,REP+"discovery_"]]
    ok(len({c["sha256"] for c in catalogs})==1 and
       all(c["md5"]=="82f9fcf273a8d0300492ee3ee7dee848" and c["n_rows"]==235122 for c in catalogs),"SOPHIE version")
    print("PASS BAS",len(pool),"candidates -> 68, first 3 split coverage",table.coverage.iloc[:3].round(8).tolist(),
          "UTC months",len(months),"trimmed to",months.month_rows.sum(),"rows, unequal overlaps",len(drift))
    print("  <- basdata/{station_coverage,split_coverage,bas_monthly,different_overlaps,omni_yearly}.csv, bas_source and interfaces; polar5/station_order.csv, replication/monthly_input.csv, both environments and catalogs")


def cluster(x,labels):
    # Preserve event weighting under duplicated cluster draws. Use small batches;
    # no 5000 x number-of-days matrix is stored.
    groups,idx=np.unique(np.asarray(labels),return_inverse=True)
    k=len(groups)
    idx=idx.reshape(-1)
    n=np.bincount(idx)
    sums=np.column_stack([np.bincount(idx,weights=v) for v in x.T])
    draws=np.random.default_rng(SEED)
    out=np.empty((B,x.shape[1]))
    for start in range(0,B,40):
        part=out[start:start+40]
        sample=draws.integers(k,size=(len(part),k))
        freq=np.array([np.bincount(s,minlength=k) for s in sample])
        part[:]=np.einsum("ik,kj->ij",freq.astype(float),sums,optimize=False)/n[sample].sum(axis=1)[:,None]
    return np.quantile(out,[.025,.975],axis=0)


def pairs(period):
    early=period==PERIODS[0]
    prefix="" if early else "discovery_"
    pairing=csv(REP+prefix+"pairing.csv")
    stage=csv(REP+prefix+"selection.csv",dtype={"scope":str}).set_index("scope").loc[period]
    counts=csv(REP+"counts.csv",dtype={"year":str}).set_index(["period","year"]).loc[(period,"all")]
    paired=pairing[pairing.status=="matched"].reset_index(drop=True)
    compare([len(pairing),len(paired),(pairing.status=="spacing").sum(),(pairing.status=="boundary").sum()],
            stage[["since_any180","matched","spacing","boundary"]].to_numpy(float),"pair denominators")
    if not early:
        ok(pairing.equals(csv(DISC+"pairing.csv")),"discovery pairs versus polar5")
    inc=csv(REP+"included_"+("early" if early else "discovery")+".csv")
    ok(inc.id.is_unique,"duplicated pair")
    compare(inc.id,paired.id,"paired IDs")
    for col in ("event_utc","control_utc"):
        compare(inc[col],paired[col].str.rstrip("Z"),col)
    e,c=(pd.to_datetime(inc[col],utc=True) for col in ("event_utc","control_utc"))
    ok(((e.dt.strftime("%Y%m%H%M")==c.dt.strftime("%Y%m%H%M"))&(e.dt.day!=c.dt.day)).all(),"UTC matching")
    ok((c.sort_values().diff().dropna()>=pd.Timedelta(hours=3)).all(),"control spacing")
    compare(paired.floor_delay_min,e.dt.minute%5,"slot floor")
    compare(paired.first_slot_at_70_offset_min,5-e.dt.minute%5,"strict post support")
    both=(inc[["min_all","min_night","min_day"]].min(axis=1)>=10)
    compare(both,inc.both,"coverage intersection")
    compare([len(inc),both.sum(),e[both].dt.date.nunique(),e[both].dt.strftime("%Y-%m").nunique()],
            counts[["matched","n","days","months"]].to_numpy(int),"common date counts")
    print("PASS",period,"matched",len(paired),"common/days/months",int(both.sum()),int(counts.days),int(counts.months),
          "<- replication/selection, pairing, included and counts")
    return inc


def from_counts(inc):
    # Reconstruct 2006-08 from raw counts, before comparing with the event-level export.
    names=["id","arm","lag","last_slot_end_utc"]
    for region in REGIONS[:3]:
        for signal in ("dN","N"):
            names.extend(f"{signal}_{region}_{s}" for s in ("stations","den","edges06","edges07","edges08"))
    p=csv(DISC+"lag_counts.csv.gz",usecols=names,
          dtype={c:"int16" for c in names if c not in ("id","arm","last_slot_end_utc")})
    shape=len(inc),2,29
    lags=np.arange(-60,81,5)
    ix=pd.MultiIndex.from_product([inc.id,["event","control"],lags],names=["id","arm","lag"])
    p=p.set_index(["id","arm","lag"])
    ok(p.index.is_unique and len(ix)==len(p),"lag table keys")
    p=p.reindex(ix)
    times=inc[["event_utc","control_utc"]].to_numpy().astype("datetime64[m]").astype("int64")
    ends=pd.to_datetime(p.last_slot_end_utc,utc=True).dt.tz_localize(None).values.astype("datetime64[m]").astype("int64")
    compare(ends.reshape(shape),(times[:,:,None]+lags)//5*5,"slot end times")
    overlap=inc.both.to_numpy(bool)
    result={}
    pooled=[]
    for region in REGIONS[:3]:
        minimum=np.full(len(inc),68)
        for signal in ("dN","N"):
            tag=signal+"_"+region+"_"
            stations=p[tag+"stations"].to_numpy()
            den=p[tag+"den"].to_numpy()
            minimum=np.minimum(minimum,stations.reshape(len(inc),-1).min(axis=1))
            links=p[[tag+f"edges0{k}" for k in THR]].values
            ok(((den>=links[:,0])&(links[:,-1]>=0)&(den<=stations*(stations-1)//2)).all() and
               (np.diff(links,axis=1)<=0).all(),"unscaled edges and denominators")
            z=links.reshape(*shape,3)
            d=den.reshape(*shape)
            use=overlap if region!="all" else np.ones(len(inc),bool)
            ok((d[use]>0).all(),"undefined density")
            rho=z[use]/d[use,...,None]
            def contrast(lo,hi):
                return rho[:,:,(lags>=lo)&(lags<=hi)].mean(axis=2)
            base=contrast(-55,-35)
            for window,(lo,hi) in zip(WINDOWS,[(-15,-5),(70,80)]):
                change=contrast(lo,hi)-base
                did=100*(change[:,0]-change[:,1])
                if region=="all":
                    for j,h in enumerate(THR):
                        pooled.append((window,signal,h,did[:,j]))
                    did=did[overlap]
                if signal=="dN":
                    for j,h in enumerate(THR):
                        result[f"{window}_{region}_r{h}"]=did[:,j]
        compare(minimum,inc["min_"+region],"minimum station count")
    x=np.column_stack([u[3] for u in pooled])
    intervals=cluster(x,inc.event_utc.str[:10])
    effects=csv(DISC+"effects.csv")
    refs=effects[(effects.region=="all")&(effects.year=="all")].set_index(["epoch","signal","threshold"])
    for j,(w,s,h,y) in enumerate(pooled):
        old=refs.loc[(w,s,h/10)]
        compare([y.mean(),*intervals[:,j]],100*old[["did","did_low","did_high"]].to_numpy(float),"polar5 all",1e-8)
    print("PASS polar5 118030 lag records, full-grid pre/strict_post dN and N at r>=.7 in pp",
          [round(v.mean(),6) for _,_,k,v in pooled if k==7],"<- polar5/lag_counts.csv.gz, effects.csv")
    return result



def run():
    basdata()
    event=csv(REP+"event_did_pp.csv.gz")
    effects=csv(REP+"effects.csv",dtype={"year":str}).set_index(["period","year","window","region","threshold"])
    old=csv(DISC+"sector_difference.csv").set_index(["window","signal","threshold"])
    rows=[]
    verified=0
    for period in PERIODS:
        inc=pairs(period)
        sub=inc[inc.both==1].reset_index(drop=True)
        data=event[event.period==period].reset_index(drop=True)
        for col in ("id","event_utc","control_utc"):
            compare(data[col],sub[col],"endpoint "+col)
        if period==PERIODS[1]:
            derived=from_counts(inc)
            for name,col in derived.items():
                compare(col,data[name],"pair-level recomputation "+name,1e-9)
        cols={}
        for win in WINDOWS:
            for k in THR:
                for region in REGIONS[:3]:
                    cols[win,region,k]=data[f"{win}_{region}_r{k}"].values
                y=cols[win,"night",k]-cols[win,"day",k]
                compare(y,data[f"{win}_night_minus_day_r{k}"],"paired night minus day",1e-9)
                cols[win,"night_minus_day",k]=y
        yr=data.event_utc.str[:4].astype(int)
        years=sorted(yr.unique())
        cases=[("full","all",np.ones(len(data),bool))]
        cases.extend(("year",str(y),(yr==y).values) for y in years)
        cases.extend(("omit",str(y),(yr!=y).values) for y in years)
        if period==PERIODS[0]:
            annual=pd.Series(cols["pre","night_minus_day",7]).groupby(yr).mean()
            chosen=sorted(annual.nsmallest(2).index)
            ok(chosen==[2000,2001],"omission rule changed")
            cases.append(("posthoc_omit","2000+2001",~yr.isin(chosen).values))
        for mode,label,use in cases:
            keys=[k for k in cols if mode in ("full","year") or k[1]=="night_minus_day"]
            values=np.column_stack([cols[k][use] for k in keys])
            days=data.event_utc[use].str[:10]
            months=days.str[:7]
            dci,mci=cluster(values,days),cluster(values,months)
            for j,(win,region,k) in enumerate(keys):
                point=values[:,j].mean()
                target=[point,*dci[:,j],*mci[:,j]]
                if mode in ("full","year"):
                    a=effects.loc[(period,label,win,region,k/10)]
                    compare([len(days),days.nunique(),months.nunique()],[a.n,a.days,a.months],"cluster denominators")
                    compare(target,a[["estimate_pp","day_low_pp","day_high_pp","month_low_pp","month_high_pp"]].to_numpy(float),
                            "paired intervals "+period+"/"+label+"/"+win+"/"+region,1e-8)
                    verified+=1
                if mode=="full" and period==PERIODS[1] and region=="night_minus_day":
                    ref=old.loc[(win,"dN",k/10)]
                    compare(target[:3],100*ref[["night_minus_day","low","high"]].to_numpy(float),"polar5 -> replication pp",1e-8)
                rows.append(dict(period=period,analysis=mode,year_or_omitted=label,signal="dN",window=win,
                           threshold=k/10,region=region,n=len(days),days=days.nunique(),months=months.nunique(),
                           estimate_pp=point,day_lo_pp=dci[0,j],day_hi_pp=dci[1,j],month_lo_pp=mci[0,j],month_hi_pp=mci[1,j]))
                if mode in ("full","posthoc_omit") and region=="night_minus_day" and k==7:
                    print(period,mode,win,"n",len(days),"pp/day95/month95",np.round(target,6).tolist())
    ok(verified==len(effects),"effect row coverage")
    print("PASS",verified,"published effect rows; day and month cluster bootstrap",B,"draws, seed",SEED,
          "<- replication/event_did_pp.csv.gz, effects.csv and polar5/sector_difference.csv")
    return pd.DataFrame(rows)


def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--write",type=Path,help="new CSV; default compares the delivered CSV")
    args=p.parse_args()
    ROOT=args.root
    result=run()
    if args.write:
        result.to_csv(args.write,index=False,float_format="%.12g",mode="x")
    else:
        target=csv("audit/sector_sensitivity.csv")
        pd.testing.assert_frame_equal(result,target,rtol=0,atol=1e-8)
    print("PASS",len(result),"rows including year omissions; no raw station data read")


if __name__=="__main__":
    main()

