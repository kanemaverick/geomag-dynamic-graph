#!/usr/bin/env python3
"""Cross-check archived station-mask cases without importing training or scoring code."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
T="extension/tables/"
F="extension/results/inference/"
E="extdata/reports/"
FULL,MASK,YEAR="full_2324","masked_2324","year_2025"
OBS="gnn_dynamic_obs"
SEEDS=[42,123,456]
HORIZONS=["h1","h2","h3","mean3"]
Q=(-50,-100)


def ok(x,why):
    if not x:
        raise ValueError(why)


def same(x,y,why,tol=0.):
    a,b=map(np.asarray,(x,y))
    ok(a.shape==b.shape,why+" shape")
    if a.dtype.kind in "biuf":
        ok(np.allclose(a,b,atol=tol,rtol=0,equal_nan=True),why)
    else:
        ok(np.array_equal(a,b),why)


def csv(name,**kw):
    return pd.read_csv(ROOT/name,**kw)


def js(name):
    return json.loads((ROOT/name).read_bytes())


def times(values):
    raw=pd.to_datetime(values,utc=True).to_numpy(dtype="datetime64[ns]")
    hourly=raw.astype("datetime64[h]")
    ok(np.all(raw==hourly),"non-integral UTC hour")
    return hourly


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def stamp(t):
    return str(t)+":00Z"


def training():
    settings=js("extension/results/config.json")
    cfg=settings["config"]
    ok(cfg==js("model/final_test/metadata.json")["config"],"main and extension configurations")
    ok((cfg["graph_signal"],cfg["history_hours"],cfg["graph_min_overlap"],cfg["graph_corr_threshold"],
        cfg["horizons"],cfg["test_seeds"])==("dH_1h",12,10,.7,[1,2,3],SEEDS),"graph threshold and units")
    ok(settings["additional_threshold_modes"]=={"gnn_absolute":"absolute","gnn_signed":"signed"},"graph modes")
    a=csv(T+"training_epochs.csv")
    b=csv(T+"training_summary.csv")
    ok(len(a)==383 and len(b)==21 and not b.duplicated(["model","seed"]).any(),"training rows")
    graphs=b[b.model.str.startswith("gnn_")]
    ok(graphs.num_params.eq(91387).all() and graphs.groupby("seed").init_sha256.nunique().eq(1).all(),"matched initialization")
    for row in b.itertuples():
        group=a[(a.model==row.model)&(a.seed==row.seed)]
        same(group.epoch,np.arange(1,len(group)+1),"epoch order")
        best=np.inf
        for x in group.itertuples():
            if x.val_mean3<best-1e-5:
                epoch,best=x.epoch,x.val_mean3
        ok(row.best_epoch==epoch and abs(row.val_rmse_mean3-best)<1e-8 and len(group)==min(30,epoch+9),"validation epoch")
    print("PASS 21 runs, 383 epochs, archived validation rule <- extension/tables/training_{epochs,summary}.csv")


def prepare(year_file,write):
    h=csv("risk/predictions_test_2023_2024.csv.gz",usecols=["time_start_utc","dst_t"])
    same(times(h.time_start_utc),np.arange("2023","2025",dtype="datetime64[h]"),"history")
    prior=h.dst_t.to_numpy(float)
    ok(min(prior[:59])>-50 and min(prior[-24:])==-23,"year-end quiet")
    prefix_file=ROOT/"audit/year_start.csv"
    new=None
    if year_file:
        ok(digest(year_file)==js(E+"summary.json")["sha256"],"2025 archive hash")
        with np.load(year_file,allow_pickle=False) as z:
            same(z["time"],np.arange("2025","2026",dtype="datetime64[h]"),"2025 index")
            new=z["dst"].astype(float)
        ok(np.isfinite(new).all(),"2025 valid hours")
        rows=[]
        for q in Q:
            early=np.flatnonzero(new[:59]<=q)
            # First, last and count suffice when there is only one quiet-history onset here.
            ok(len(early) and early[0]<24 and np.max(np.diff(early))<=24,"ambiguous prefix")
            rows.append(dict(threshold_nT=q,first_idx=early[0],last_idx=early[-1],n_le=len(early)))
        if write:
            pd.DataFrame(rows).to_csv(prefix_file,index=False,mode="x")
        pd.testing.assert_frame_equal(pd.DataFrame(rows),csv("audit/year_start.csv"))
        print("PASS authorized 2025 time and Dst, 59 h boundary aggregates <- extdata/reports/summary.json and hourly_2025.npz")
    prefix=csv("audit/year_start.csv").set_index("threshold_nT")
    crossings=csv(E+"crossings.csv")
    with np.load(ROOT/(F+YEAR+".npz"),allow_pickle=False) as z:
        # Persistence error is y(t)-y(t+h). Integrate first differences in memory,
        # anchored by one confirmed onset. Never write the reconstructed series.
        delta=z["persistence"][0]
    anchor=crossings[crossings.status=="confirmed"].iloc[0]
    v=np.r_[0.,np.cumsum(-delta[:,0])]
    v=np.r_[v,v[-2]-delta[-1,1:]]
    v+=anchor.onset_nT-v[int(anchor["index"])-59]
    if new is not None:
        same(v,new[59:],"2025 in-memory check")
    for q in Q:
        status=crossings[crossings.threshold_nT==q]
        left=status[status.status=="left_censored"]
        same(left["index"],[prefix.loc[q,"first_idx"]],"left boundary")
        ok(left.iloc[0].onset_nT<=q,"onset value")
        same(prefix.loc[q,"n_le"]+(v<=q).sum(),js(E+"summary.json")["first_crossings"][str(q)]["hours_le"],"2025 count")
    print("PASS year boundary: last 24 h maximum disturbance",min(prior[-24:]),"nT; Jan 1 confirmations are not forecastable",
          "<- risk/predictions_test_2023_2024.csv.gz, extdata/reports/crossings.csv, audit/year_start.csv, persistence errors")
    return prior,v,prefix


def calendar(case,q,axis,series,prefix):
    # series starts at original hour index 59. ready counts t-23 through t.
    run=58-int(prefix.loc[q,"last_idx"]) if case==YEAR else 59
    truth=[int(prefix.loc[q,"first_idx"])] if case==YEAR else []
    mask=[]
    for j,y in enumerate(series,59):
        if y<=q and run>=24:
            truth.append(j)
        run=run+1 if y>q else 0
        mask.append(run>=24)
    if case==YEAR:
        independent=csv(E+"crossings.csv")
        same(truth,independent.loc[independent.threshold_nT==q,"index"],"extdata crossings")
    tab=csv(T+"first_crossings.csv")
    rows=tab[(tab.case==case)&(tab.threshold_nT==q)]
    same(times(rows.event_start_utc),axis[truth],"first crossing start")
    same(times(rows.event_end_utc),axis[truth]+1,"first crossing end")
    same(rows.confirmed_using_prior_december,np.ones(len(rows)),"prior December confirmation")
    same(rows.within_segment=="left_censored",np.array(truth)<24,"left status")
    eligible=[e for e in truth if e>=60]
    ok(all(62<=e<len(axis)-3 for e in eligible),"incomplete event lead support")
    same(rows.n_available,np.where(np.array(truth)<60,0,3),"available leads")
    return truth,np.asarray(mask[:-3])


def alarms(case,q,axis,series,forecast,truth,ready,mode):
    risk=mode=="risk_3h"
    ahead=1 if mode=="pre_1h" else 3
    mask=ready if risk else series[:-3]>q
    signal=forecast[:,2] if mode=="pre_3h_exact" else forecast[:,:ahead].min(1)
    trigger=np.flatnonzero(mask&(signal<=q))+59
    groups=[]
    for t in trigger:
        if risk:
            if not groups or t-groups[-1][-1]>=3:
                groups.append([t])
        elif groups and t-groups[-1][-1]<=24:
            groups[-1].append(t)
        else:
            groups.append([t])
    lookup={e-h:e for e in truth for h in range(1,ahead+1)}
    hits={}
    episodes=[]
    for i,g in enumerate(groups,1):
        match=next((t for t in g if t in lookup and lookup[t] not in hits),None)
        if match is not None:
            event=lookup[match]
            hits[event]=event-match
        episodes.append((i,stamp(axis[g[0]]+1),stamp(axis[g[-1]]+1),len(g),
                         stamp(axis[match]+1) if match is not None else "",
                         stamp(axis[event]+1) if match is not None else ""))
    E=len(truth)
    A=len(episodes)
    H=len(hits)
    na=sum(e<60 for e in truth)
    result=[int(mask.sum()),len(trigger),A,A-H,H,E,E-na,na,E-na,E-na,na,E-H,E-na-H,
            *[list(hits.values()).count(h) for h in range(1,4)]]
    return result,hits,episodes


def check_alarms(case,q,model,mode,axis,truth,stat,hits,episodes,summary,records,basis):
    key=(case,q,model,mode)
    cols="eligible_issue_hours raw_trigger_hours n_alerts false_alarms hits n_events_all n_events_confirmed_within_segment n_left_censored n_eligible n_complete n_unforecastable misses_all misses_eligible lead_1h lead_2h lead_3h".split()
    ref=summary.loc[(*key,basis)]
    same(stat,ref[cols].to_numpy(int),"warning summary "+str(key))
    a,f,h,n,ne=stat[2],stat[3],stat[4],stat[5],stat[8]
    same([f/a if a else np.nan,h/n,h/ne,h/(n+f),h/(ne+f)],
         ref[["far","pod_all","pod_eligible","csi_all","csi_eligible"]].to_numpy(float),"rates",1e-10)
    if basis!="ensemble":
        return
    rows=records[key]
    expected={stamp(axis[e]+1):("hit" if e in hits else "unforecastable" if e<60 else "miss",hits.get(e,0)) for e in truth}
    actual={x.event_end_utc:(x.outcome,int(x.lead_h or 0)) for x in rows if x.event_end_utc}
    ok(expected==actual,"event ledger "+str(key))
    logged=[(int(x.alert_id),x.first_issue_end_utc,x.last_issue_end_utc,int(x.n_accepted_trigger_hours),
             x.matched_issue_end_utc,x.event_end_utc) for x in rows if x.alert_id]
    ok(logged==episodes and len(rows)==len(truth)+f,"alarm ledger "+str(key))


def bootstrap_plan(t):
    rng=np.random.default_rng(20261223)
    plan=[]
    years=t.astype("datetime64[Y]")
    for year in np.unique(years):
        ii=np.flatnonzero(years==year)
        m,r=divmod(len(ii),48)
        for length,count in [(48,m),(r,1)]:
            if not length or not count:
                continue
            start=rng.integers(ii[0],ii[-1]+2-length,size=(2000,count))
            ok(np.all(years[start]==years[start+length-1]),"year-straddling block")
            plan.append((start,length))
    return plan


def rmse_draws(plan,error):
    # Scalar time integration per horizon keeps working arrays small.
    out=np.zeros((2000,3))
    for j,row in enumerate(error.T):
        prefix=np.r_[0.,np.cumsum(row*row)]
        for starts,k in plan:
            out[:,j]+=(prefix[starts+k]-prefix[starts]).sum(axis=1)
    rms=np.sqrt(out/len(error))
    return np.column_stack([rms,rms.mean(axis=1)])


def metric(y,err):
    rmse=np.sqrt(np.mean(err**2,axis=0))
    a,b=y-y.mean(axis=0),y+err-(y+err).mean(axis=0)
    r=(a*b).sum(axis=0)/np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    scores=np.column_stack([rmse,abs(err).mean(axis=0),r,err.mean(axis=0)])
    return np.vstack([scores,scores.mean(axis=0)])



def original(root_file,z,y,t):
    ref=csv(T+"reconstruction_27.csv").set_index(["model","seed"])
    seen=set()
    count=0
    for a in pd.read_csv(root_file,chunksize=len(t)):
        model,seed=a.model.iloc[0],int(a.seed.iloc[0])
        ok(a.model.nunique()==a.seed.nunique()==1 and (model,seed) not in seen,"forecast series key")
        seen.add((model,seed))
        same(times(a.time_utc),t,"model clock")
        same(a[["obs_h1","obs_h2","obs_h3"]],y,"target alignment")
        x=a[["pred_h1","pred_h2","pred_h3"]].to_numpy(dtype="f4").astype(float)
        delta=abs(z[model][SEEDS.index(seed)]+y-x)
        r=ref.loc[model,seed]
        count+=int((delta>0).sum())
        same([(delta>0).sum(),delta.max()],[r.nonidentical_values,r.max_abs_nT],"reference values",1e-15)
        ok(delta.max()<2e-8 if model=="ridge_dst_sw" else delta.max()==0,"changed original forecast")
    ok(len(seen)==len(ref)==27,"model coverage")
    print("PASS 27 series,",len(t)*3*27,"component values,",count,"ridge float deltas <- model/final_test/predictions_test.csv.gz")


def graphs(case,z,t,manifest):
    g=csv(T+case+"_graph.csv.gz")
    same(times(g.time_start_utc),t,"graph UTC")
    same(times(g.issue_end_utc),t+1,"release UTC")
    same(g[manifest["graph_columns"]],z["graph"],"graph NPZ")
    n,k,d,p,m=z["graph"].T
    ok(((n<= (68 if case==FULL else 15))&(k<=n*(n-1)//2)&(d<=k)&(p+m<=d)&(m>=0)&(p>=0)).all(),"graph bounds")
    a=csv(T+"coverage.csv").set_index("case").loc[case]
    same([len(t),n.mean(),n.min(),n.max(),(d==0).sum(),(p==0).sum(),(m>0).sum()],
         [a.n_issues,a.n_valid_mean,a.n_valid_min,a.n_valid_max,a.n_no_pairs,a.n_zero_positive,a.n_any_negative],"coverage",1e-9)
    if case==YEAR:
        h=csv(E+"hourly_coverage.csv")
        v=h[h.eligible==1]
        same(times(v.time_utc),t,"independent 2025 clock")
        same(v[["common_pairs","valid_pairs","positive_edges"]],z["graph"][:,1:4],"independent 2025 graph counts")
    print("PASS",case,"releases",str(t[0]+1),str(t[-1]+1),len(t),"mean nodes",round(float(n.mean()),4),
          "zero positive",int((p==0).sum()),"negative present",int((m>0).sum()))


def run(args):
    training()
    prior,new,prefix=prepare(args.year,args.new_prefix)
    manifest=js(F+"manifest.json")
    ok(manifest["data_2025_sha256"]==js(E+"summary.json")["sha256"],"year ID")
    same(manifest["retained_codes"],js(E+"summary.json")["active_codes"],"retained 15")
    ok(manifest["seeds"]==SEEDS and len(manifest["retained_codes"])==15,"design")
    models=manifest["model_order"]
    metrics=csv(T+"metrics.csv").set_index(["case","model","seed_basis","horizon"]).sort_index()
    summary=csv(T+"warning_summary.csv").set_index(["case","threshold_nT","model","mode","seed_basis"]).sort_index()
    from collections import defaultdict
    records=defaultdict(list)
    for row in csv(T+"warning_ledger.csv",keep_default_na=False).itertuples():
        records[row.case,row.threshold_nT,row.model,row.mode].append(row)
    oldlead=csv("lead/lead_events.csv")
    boot={}
    alarms_by_event={}
    overlap=[]
    joint=[]
    fixed={}
    check_rows=0
    for case in (FULL,MASK,YEAR):
        axis=np.arange("2025","2026",dtype="datetime64[h]") if case==YEAR else np.arange("2023","2025",dtype="datetime64[h]")
        series=new if case==YEAR else prior[59:]
        t=axis[59:-3]
        day=t+1
        seam=np.datetime64("2024-01-01","h")
        same([np.sum((day>=seam)&(day<seam+24)), np.sum((t<seam)&(t+3>=seam))],
             [0,0] if case==YEAR else [24,3],"2024 New Year releases, labels")
        ok(not np.any(day<axis[0]+24),"first day issues")
        y=np.column_stack([series[i:len(t)+i] for i in (1,2,3)])
        state={q:calendar(case,q,axis,series,prefix) for q in Q}
        plan=bootstrap_plan(t)
        file=ROOT/(F+case+".npz")
        ok(digest(file)==manifest["cases"][case]["file_sha256"],"inference bytes")
        ens=csv(T+case+"_ensemble_errors.csv.gz")
        same(times(ens.issue_end_utc),t+1,"ensemble clock")
        with np.load(file,allow_pickle=False) as z:
            same(t,z["time"],"case clock")
            graphs(case,z,t,manifest)
            if case==FULL:
                original_graph=z["graph"].copy()
                original(ROOT/"model/final_test/predictions_test.csv.gz",z,y,t)
            if case==MASK:
                ok(np.all(z["graph"]<=original_graph),"subgraph counts exceed full network")
            for name in models:
                err=z[name]
                ok(err.shape==(3,len(t),3) and np.isfinite(err).all(),"error tensor")
                if name=="persistence":
                    same(err[0],series[:-3,None]-y,"persistence identity")
                if name in ("persistence","ridge_dst_sw","mlp_dst_sw","obrien_mcpherron_2000"):
                    if case==FULL:
                        fixed[name]=hashlib.sha256(err.tobytes()).digest()
                    if case==MASK:
                        ok(hashlib.sha256(err.tobytes()).digest()==fixed[name],"nonstation baseline changed")
                pred=(err+y).astype("f4").mean(axis=0).astype(float)
                delta=pred-y
                same(delta,ens[[f"{name}_error_h{k}" for k in (1,2,3)]],"ensemble",1e-10)
                point=metric(y,delta)[:,0]
                boot[case,name]=(point,rmse_draws(plan,delta))
                for basis,d in zip(["ensemble","42","123","456"],[delta,*err]):
                    scores=metric(y,d)
                    old=metrics.loc[(case,name,basis)].loc[HORIZONS,["rmse_nT","mae_nT","r","bias_nT"]]
                    same(scores,old,"metrics "+case+"/"+name+"/"+basis,1e-9)
                    for q,(truth,ready) in state.items():
                        for mode in ("pre_1h","pre_3h_exact","pre_upto_3h","risk_3h"):
                            st,hits,eps=alarms(case,q,axis,series,d+y,truth,ready,mode)
                            check_rows+=1
                            check_alarms(case,q,name,mode,axis,truth,st,hits,eps,summary,records,basis)
                            if basis!="ensemble" or mode not in ("pre_upto_3h","risk_3h"):
                                continue
                            if case==FULL:
                                alarms_by_event[name,q,mode]=hits
                                if name in oldlead:
                                    prev=oldlead[(oldlead.threshold_nT==q)&(oldlead.protocol==("merge24" if mode=="pre_upto_3h" else "cooldown3"))]
                                    same(times(prev.event_start_utc),axis[truth],"lead wide UTC")
                                    same(prev[name].fillna(0),[hits.get(i,0) for i in truth],"lead per-event L")
                            elif case==MASK:
                                prev=alarms_by_event[name,q,mode]
                                a,b=set(prev),set(hits)
                                joint.append(dict(model=name,threshold_nT=q,mode=mode,events=len(truth),full=len(a),masked=len(b),
                                                  both=len(a&b),only_full=len(a-b),only_masked=len(b-a),neither=len(truth)-len(a|b)))
                                for e in truth:
                                    overlap.append(dict(model=name,threshold_nT=q,mode=mode,event_start_utc=stamp(axis[e]),event_end_utc=stamp(axis[e]+1),
                                                        full_L=prev.get(e),masked_L=hits.get(e),
                                                        status="both" if e in a&b else "full_only" if e in a else "masked_only" if e in b else "neither"))
                            if name==OBS and mode=="pre_upto_3h":
                                print(" ",q,"hits/all/eligible",st[4],st[5],st[8],"false/alerts",st[3],st[2],
                                      "first alert end",eps[0][1] if eps else "none")
    ok(check_rows==len(summary)==1056 and len(records)==264 and len(metrics)==528,"archived coverage")
    print("PASS 528 RMSE/MAE/r/bias rows, 1056 alert rows, 264 ensemble ledgers, original lead L",
          "<- extension/results/inference, extension/tables, lead/lead_events.csv")
    tests=csv(T+"bootstrap.csv")
    ok((tests.repeats==2000).all() and (tests.block_hours==48).all() and
       (tests.resampling_seed==20261223).all() and
       not tests.duplicated(["case_a","model_a","case_b","model_b","horizon"]).any(),"block design")
    for row in tests.itertuples():
        j=HORIZONS.index(row.horizon)
        pa,bs=boot[row.case_a,row.model_a]
        pb,bt=boot[row.case_b,row.model_b]
        lo,hi=np.percentile(bs[:,j]-bt[:,j],[2.5,97.5])
        same([pa[j],pb[j],pa[j]-pb[j],lo,hi],[row.rmse_a,row.rmse_b,row.delta_nT,row.lo95,row.hi95],"paired RMSE interval",1e-9)
    ok(len(tests)==176,"contrast total")
    print("PASS 176 paired contrasts (48 h, UTC year strata, 2000 draws) <- extension/tables/bootstrap.csv")
    for item in joint:
        if item["model"]==OBS and item["mode"]=="pre_upto_3h":
            print("Overlap",item["threshold_nT"],"both/full-only/masked-only",item["both"],item["only_full"],item["only_masked"])
    for name,table in (("mask_events.csv",overlap),("mask_overlap.csv",joint)):
        dest=ROOT/"audit"/name
        frame=pd.DataFrame(table)
        if args.write:
            frame.to_csv(dest,index=False,mode="x",float_format="%.0f")
        else:
            pd.testing.assert_frame_equal(frame,pd.read_csv(dest),check_dtype=False)
        print("PASS",name,len(frame))


def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--write",action="store_true",help="create new mask tables only")
    p.add_argument("--year",type=Path,help="optional authorized 2025 annual archive")
    p.add_argument("--new-prefix",action="store_true",help="create new 2025 threshold aggregates from --year")
    args=p.parse_args()
    ROOT=args.root
    if args.new_prefix and not args.year:
        p.error("--new-prefix needs --year")
    run(args)


if __name__=="__main__":
    main()

