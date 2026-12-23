#!/usr/bin/env python3
"""Independent 2005-only replay from released five-minute support counts."""
import argparse
import hashlib
import numpy as np
from sectors import cluster, pd, json, Path, ok

ROOT=Path(__file__).resolve().parents[1]/"replay"


def tab(name):
    return pd.read_csv(ROOT/name,float_precision="round_trip")


def same(a,b,why,tol=0.):
    a,b=np.asarray(a),np.asarray(b)
    ok(a.shape==b.shape and np.allclose(a,b,rtol=0,atol=tol,equal_nan=True),why)


def minute(s):
    return (pd.to_datetime(s,utc=True).to_numpy(dtype="datetime64[m]")-np.datetime64("2005","m")).astype(int)


def rank_stats(x,y,blocks,w):
    # Bin each observation according to the positive thresholds it exceeds.
    # Positive ties enter together. Negative ties contribute half to AUC.
    keys=np.unique(-x[y])
    code=blocks*(len(keys)+1)
    def histogram(mask,side):
        idx=code[mask]+np.searchsorted(keys,-x[mask],side=side)
        return np.bincount(idx,minlength=53*(len(keys)+1)).reshape(53,-1).astype(float)
    exact=histogram(y,"left")
    incl=histogram(~y,"left").cumsum(axis=1)
    strict=histogram(~y,"right").cumsum(axis=1)
    out=[]
    for start in range(0,len(w),48):
        freq=w[start:start+48]
        add=np.einsum("ij,jk->ik",freq,exact,optimize=False)
        wrong=np.einsum("ij,jk->ik",freq,incl,optimize=False)
        greater=np.einsum("ij,jk->ik",freq,strict,optimize=False)
        good=np.cumsum(add,axis=1)
        p=good[:,-1]
        n=wrong[:,-1]
        ok(((p>0)&(n>0)).all(),"empty bootstrap class")
        ap=np.sum(add*good/np.maximum(1,good+wrong),axis=1)/p
        auc=1-np.sum(add*(greater+wrong),axis=1)/(2*p*n)
        out.append(np.column_stack([ap,p/(p+n),auc]))
    return np.vstack(out).T


def run():
    catalog=json.loads((ROOT/"catalog.json").read_bytes())
    ok(catalog["sha256"]==json.loads((ROOT.parent/"replication/catalog.json").read_bytes())["sha256"],"catalog")
    info=json.loads((ROOT/"score_audit.json").read_bytes())
    ok(info["plan_sha256"]==hashlib.sha256((ROOT/"replay-plan.md").read_bytes()).hexdigest(),"plan hash")
    source=json.loads((ROOT.parent/"basdata/interface.json").read_bytes())
    ok(info["polar_sha256"]==source["sha256"],"hourly source")
    total=365*1440
    grid=np.arange(0,total,5)
    legal=(grid>=115)&(grid+15<total)
    scores=tab("scores.csv.gz")
    same(minute(scores.utc),grid,"clock")
    same(scores.legal,legal,"year support")
    same(scores.known_legal,legal,"catalog gap")
    table=tab("support.csv.gz")
    same(minute(table.utc),grid[13:],"support clock")
    a=table.reindex(np.arange(-13,len(table)))
    active=(a.night_stations>=10)&(a.day_stations>=10)
    diff=(a.day_edges/a.day_pairs-a.night_edges/a.night_pairs).where(active)
    def window(series,steps):
        return np.column_stack([series.shift(i).values for i in steps]).mean(axis=1)
    S=window(diff,[2,1,0])-window(diff,[10,9,8,7,6])
    activity=window(a.activity_p90,[2,1,0])
    use=legal&np.isfinite(S)
    same(scores.eligible,use,"all eight usable endpoints")
    same(scores.S,np.where(legal,S,np.nan),"day-night S",1e-13)
    same(scores.activity[use],activity[use],"activity p90",1e-10)
    catalog=tab("events.csv")
    event=minute(catalog.event_utc)
    ok(len(event)==725 and np.all(np.diff(event)>=180),"isolated events")
    # Expand each event into (t,t+15] opportunities, excluding t=event.
    latest=(event-1)//5
    ix=latest[:,None]-[0,1,2]
    same(legal[ix].sum(axis=1),catalog.legal_windows,"support by event")
    same(use[ix].sum(axis=1),catalog.score_windows,"covered events")
    y=np.zeros(len(grid),bool)
    y[ix]=True
    same(scores.y[legal],y[legal],"positive flags")
    block=grid//(7*1440)
    calendar=tab("calendar_blocks.csv")
    for label,mask in [("all_ticks",grid>=0),("legal",legal),("eligible",use),("positive",use&y)]:
        same(np.bincount(block[mask]),calendar[label],"calendar "+label)
    draws=np.random.default_rng(20261223).integers(53,size=(5000,53))
    w=np.vstack([np.ones(53),*[np.bincount(row,minlength=53) for row in draws]])
    reg=tab("issues.csv")
    perf=tab("alarm_metrics.csv").set_index(["method","denominator"])
    results={}
    print("PASS 2005 only",len(grid),"ticks,",legal.sum(),"legal,",use.sum(),"scored,",(use&y).sum(),
          "positive,",int((catalog.score_windows>0).sum()),"covered events <- replay/support and scores CSV, events.csv")
    for method,x in [("S",S),("activity",activity)]:
        ap,rate,auc=rank_stats(x[use],y[use],block[use],w)
        for key,t in zip(("ap","rate","auc","ap_minus_rate"),(ap,rate,auc,ap-rate)):
            results[method+"_"+key]=t
        second=grid>=181*1440
        cut=np.quantile(x[use&~second],.99)
        raw=np.flatnonzero(use&second&(x>=cut))
        issued=[]
        for t in raw:
            if not issued or t>=issued[-1]+3:
                issued.append(t)
        t=grid[issued]
        hits=y[issued]
        rows=reg[reg.method==method]
        same(minute(rows.time_utc),t,"actual issues")
        same(hits,rows.hit,"slot hits")
        lead=event[np.searchsorted(event,t[hits],side="right")]-t[hits]
        same(rows.lead_min[rows.hit==1],lead,"release-to-event lead")
        same(minute(rows.target_utc[rows.hit==1]),t[hits]+lead,"hit identity")
        ok(len(np.unique(t[hits]+lead))==hits.sum(),"one-to-one")
        future=event>=181*1440
        covered=(use[ix]&second[ix]).any(axis=1)
        for d,den in [("all",future.sum()),("covered",(future&covered).sum())]:
            ref=perf.loc[method,d]
            h,f=hits.sum(),len(hits)-hits.sum()
            same([len(raw),len(t),h,f,den,den-h,(use&~second).sum(),(use&second).sum()],
                 ref[["triggers","issues","hits","false_alarms","events","misses","h1_n","h2_n"]],"half-year denominators")
            same([cut,h/den,f/len(t),h/(den+f)],ref[["q99","POD","FAR","CSI"]],"alarm rates",1e-12)
        print("PASS",method,"H2 all/covered",int(future.sum()),int((future&covered).sum()),"q99",round(cut,8),
              "triggers/alerts/hits",len(raw),len(t),hits.sum(),"<- replay/issues.csv, alarm_metrics.csv")
    results["S_ap_common"]=results["S_ap"]
    results["S_minus_activity_ap"]=results["S_ap"]-results["activity_ap"]
    for r in tab("annual.csv").itertuples():
        v=results[r.metric]
        same([v[0],*np.quantile(v[1:],[.025,.975])],[r.estimate,r.low,r.high],"annual "+r.metric,1e-10)
    print("PASS 10 annual estimates and CIs. S AP, prevalence, AUC",
          [round(float(results[n][0]),8) for n in ["S_ap","S_rate","S_auc"]],"<- replay/annual.csv, calendar_blocks.csv")
    pairs=tab("pairing.csv")
    same(minute(pairs.event_utc),event,"case events")
    pairs=pairs[pairs.status=="matched"]
    inc=tab("case_inclusion.csv")
    ok(list(pairs.id)==list(inc.id),"pair IDs")
    take=(inc[["min_sites_night","min_sites_day","min_sites_all"]].min(axis=1)>=10)
    same(take,inc.both,"case denominators")
    z=inc[take]
    days=pairs.event_utc.to_numpy()[take.to_numpy()]
    x=[100*(z["event_"+key+"_change"]-z["control_"+key+"_change"]) for key in ["all","night","day"]]
    arr=np.column_stack([*x,x[1]-x[2]])
    dc=cluster(arr,[s[:10] for s in days])
    mc=cluster(arr,[s[:7] for s in days])
    for j,r in enumerate(tab("case_effects.csv").itertuples()):
        same([len(z),arr[:,j].mean(),*dc[:,j],*mc[:,j]],
             [r.n,r.did_pp,r.day_low_pp,r.day_high_pp,r.month_low_pp,r.month_high_pp],"separate 2005 case analysis",1e-8)
    print("PASS independent 2005 case subset",len(z),"night-day pp",round(float(arr[:,-1].mean()),6),
          "<- replay/{pairing,case_inclusion,case_effects}.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT.parent)
    ROOT=p.parse_args().root/"replay"
    run()

