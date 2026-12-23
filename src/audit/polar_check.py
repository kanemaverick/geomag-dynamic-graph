#!/usr/bin/env python3
"""Independent BAS replay from stored errors and public summaries. Never export target series."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
POL=BASE/"polar"
OUT=POL/"outputs"
MODELS="persistence ridge_index_sw mlp_index_sw nograph_station_gru gnn_identity gnn_static_qd gnn_dynamic_perm gnn_dynamic_obs".split()
SEEDS=[42,123,456]
RUNS=["42","123","456","ensemble"]
GRID=np.arange("2006-01-01","2009-01-01",dtype="datetime64[h]")
IX=np.arange(59,len(GRID)-3)
YEARS=GRID.astype("datetime64[Y]").astype(int)+1970


def need(v,why):
    if not v:
        raise ValueError(why)


def same(x,y,name,tol=0):
    x,y=np.asarray(x),np.asarray(y)
    ok=x.shape==y.shape and (np.allclose(x,y,atol=tol,rtol=0) if tol else np.array_equal(x,y))
    need(ok,name)


def utc(i):
    return str(GRID[0]+np.timedelta64(int(i),"h"))+":00Z"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(file):
    with file.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tab(name,key):
    a=rows(POL/"tables"/(name+".csv"))
    b={tuple(r[k] for k in key.split()):r for r in a}
    need(len(a)==len(b),"duplicate "+name)
    return b


def js(path):
    return json.loads(path.read_bytes())


def check_source(task,training):
    cfg=js(OUT/f"{task}_config.json")
    frozen=js(OUT/f"{task}_frozen.json")
    audit=js(OUT/f"{task}_audit.json")
    need(cfg["target"]==task and cfg["scale_nT"]==(1 if task=="dst" else 10),"index scale")
    need(cfg["input_sha256"]==js(BASE/"basdata/interface.json")["sha256"],"data hash")
    need(cfg["model_order"]==MODELS and set(cfg["fields"])&{"ae","au","al","dst"}=={task},"feature isolation")
    need(cfg["plan_sha256"]==sha(POL/"polar-plan.md"),"plan")
    need(cfg["config"]["graph_signal"]=="dN_1h" and cfg["config"]["graph_corr_threshold"]==.7,"graph")
    need(cfg["training_last"]=="2004-12-31T23" and cfg["validation_last"]=="2005-12-31T23","split dates")
    for name,d in cfg["source_sha256"].items():
        need((POL/name).resolve().is_relative_to(POL) and sha(POL/name)==d,"source "+name)
    need(audit["sha256"]==sha(OUT/f"{task}_evidence.npz"),"errors hash")
    need(audit["issue_index_sha256"]==hashlib.sha256(IX.astype("<i8").tobytes()).hexdigest(),"index hash")
    logs=[json.loads(x) for x in (OUT/f"{task}_elapsed.jsonl").read_bytes().splitlines()]
    g,=(r for r in logs if r["event"]=="SPLIT")
    need(g["train_n"]==70128-62 and g["val_n"]==8760-62 and g["train_last_target"]==70127
         and g["val_first_input"]==70128 and g["val_last_target"]==78887,"split isolation")
    groups=defaultdict(list)
    for item in logs:
        groups[item["event"],item.get("model"),item.get("seed")].append(item)
    total=0
    for seed in SEEDS:
        initials=set()
        for model in MODELS[2:]:
            start,=groups["START",model,seed]
            end,=groups["COMPLETE",model,seed]
            row=training[task,model,str(seed)]
            epochs=groups["EPOCH",model,seed]
            best=np.inf
            pick=0
            for i,e in enumerate(epochs,1):
                score=sum(e["val_rmse_h"])/3
                need(i==e["epoch"] and abs(score-e["val_rmse_mean3"])<1e-9,"epoch log")
                better=score<best-1e-5
                need(e["improved"]==better,"early stopping")
                if better:
                    best,pick=score,i
            need(pick==end["best_epoch"]==int(row["best_epoch"]) and
                 len(epochs)==int(row["epochs"])==min(30,pick+9) and
                 abs(float(row["val_rmse_mean3"])-best)<1e-7,"selection")
            need(end["sha256"]==row["weight_sha256"]==frozen[f"{task}_{model}_{seed}.npz"],"checkpoint identity")
            if model.startswith("gnn_"):
                need(start["num_params"]==end["num_params"]==int(row["params"])==91387,"graph size")
                initials.add(start["init_sha256"])
            total+=len(epochs)
        need(len(initials)==1,"initialization within seed")
    print("PASS",task,"18 fits,",total,"epochs, split, selection, feature list, input/source hashes")
    return audit


def reconstruct(task,persistence):
    # Anchor an integrated relative series at the 2007 annual minimum.
    # No observations are saved or printed.
    v=np.r_[0.,-np.cumsum(persistence[:,0])]
    v=np.r_[v,v[-2]-persistence[-1,1:]]
    subyear=YEARS[59:]
    year={int(r["year"]):r for r in rows(BASE/"basdata/omni_yearly.csv")}
    v+=float(year[2007][task+"_min"])-v[subyear==2007].min()
    need(np.array_equal(v,np.rint(v)),"non-integer index")
    y=np.column_stack([v[h:h+len(IX)] for h in (1,2,3)])
    same(v[:-3,None]-y,persistence,"persistence + three horizons")
    for yy in (2007,2008):
        a=v[subyear==yy]
        same([min(a),max(a)],[float(year[yy][task+k]) for k in ("_min","_max")],"annual range")
        if task=="ae":
            h=hashlib.sha256()
            for t,x in zip(GRID[59:][subyear==yy],a):
                label=str(t).replace("-","").replace("T","")
                h.update((label+","+str(int(x))+"\n").encode("ascii"))
            r,=(r for r in rows(BASE/"aecheck/scalar.csv") if int(r["year"])==yy)
            need(h.hexdigest()==r["nasa_series_sha256"]==r["published_series_sha256"]==r["reduced_series_sha256"],
                 "canonical hourly AE")
    print("PASS",task,"persistence time alignment and 2007/08 extrema",
          "+ 2007/08 AE hashes against three sources" if task=="ae" else "")
    return v,y


def history(task,v,ready,events,records):
    hit=(v<=-50 if task=="dst" else v>=500)
    # Only indices >=59 can be inferred. At index 82, a full history is present.
    # Prior to that, test consistency with any run length through index 58.
    options=[]
    for prior in range(25):
        run=prior
        prefix=[]
        for x in hit[:23]:
            run=0 if x else run+1
            prefix.append(run>=24)
        if np.array_equal(prefix,ready[:23]):
            options.append(prior)
    need(bool(options),"first 23 release flags")
    past=np.r_[0,np.cumsum(hit)]
    clear=past[24:]-past[:-24]==0
    same(ready[23:],clear[:-3],"24h including current")
    observed=np.flatnonzero(clear[:-1]&hit[24:])+83
    same(observed,events[events>=83],"event starts")
    need(np.all(np.diff(events)>24),"non-isolated event")
    opportunities=set(IX[ready])
    support={}
    ledger={r["event_end_utc"]:r for r in records if r["target"]==task}
    need(set(ledger)=={utc(t+1) for t in events},"event sets")
    for t in events:
        r=ledger[utc(t+1)]
        ahead=[h for h in (1,2,3) if t-h in opportunities]
        need(r["event_start_utc"]==utc(t) and len(ahead)==int(r["opportunities"])
             and r["possible_leads_to_end_h"]=="|".join(map(str,ahead)) and
             int(r["confirmed_in_segment"])==int(t>=24) and int(r["confirmed_with_december"])==1,"event support")
        support[int(t)]=len(ahead)
    print("PASS",task,"confirmed events",len(events),"pre-reconstruction support",int((events<83).sum()),
          "eligible",len(opportunities),"complete events",sum(n==3 for n in support.values()),
          "first 23 ready flags checked for prefix compatibility only")
    return support


def alarms(task,model,seed,ready,signal,support,a,ledger):
    first=signal.argmax(1)+1
    triggers=IX[signal.any(1)&ready]
    issued=[]
    for i in triggers:
        if not issued or i>=issued[-1]+3:
            issued.append(i)
    lookup={e-h:e for e in support for h in (1,2,3)}
    matches={lookup[i]:i for i in issued if i in lookup}
    hits=len(matches)
    complete=sum(x==3 for x in support.values())
    eligible=sum(x>0 for x in support.values())
    E=len(support)
    A=len(issued)
    F=A-hits
    leads=[e-i for e,i in matches.items()]
    check=[int(ready.sum()),len(triggers),len(triggers)-A,A,hits,F,E,E,eligible,complete,E-eligible,
           E-hits,eligible-hits,*[leads.count(x) for x in (1,2,3)]]
    keys="eligible_issue_hours trigger_hours suppressed alerts hits false_alarms events_all events_internal events_eligible events_complete events_unforecastable misses_all misses_eligible hits_lead_end_1 hits_lead_end_2 hits_lead_end_3"
    same(check,[int(a[k]) for k in keys.split()],"alert counts")
    need(float(a["threshold_nT"])==(-50 if task=="dst" else 500),"threshold")
    for key,n,d in (("far",F,A),("pod_all",hits,E),("pod_eligible",hits,eligible),("csi_all",hits,E+F),
                    ("csi_eligible",hits,eligible+F),("mean_lead_end_h",sum(leads),hits)):
        need(abs(float(a[key])-n/d)<1e-10 if d else a[key]=="NA",key)
    issued_rows=[r for r in ledger if r["alert_id"]]
    need(len(issued_rows)==A and len(ledger)==E+F,"ledger length")
    missed={utc(e+1) for e in support if e not in matches}
    need({r["event_end_utc"] for r in ledger if not r["alert_id"]}==missed,"miss identities")
    for j,(i,r) in enumerate(zip(issued,issued_rows),1):
        e=lookup.get(i)
        need(int(r["alert_id"])==j and r["t_start_utc"]==utc(i) and r["issue_end_utc"]==utc(i+1)
             and int(r["first_forecast_crossing_h"])==first[i-59],"issue UTC")
        if e is not None:
            need(r["outcome"]=="hit" and r["event_end_utc"]==utc(e+1) and
                 int(r["lead_to_end_h"])==e-i and int(r["lead_to_start_h"])==e-i-1,"hit match")
        else:
            need(r["outcome"]=="false_alarm" and not r["event_end_utc"],"false match")
    if model==MODELS[-1] and seed=="ensemble":
        print("PASS",task,"dynamic triggers/issues/hits/false/early",len(triggers),A,hits,F,sum(h>=2 for h in leads))


def metrics(task,y,err,w,ref,means,cis):
    # Reductions per series avoid forming a full resampled time x run tensor.
    for period in ("all","2006","2007","2008"):
        k=np.ones(len(IX),bool) if period=="all" else YEARS[IX]==int(period)
        n=int(k.sum())
        b=IX[k]//168
        blocks=np.bincount(b,minlength=157)
        denom=np.einsum("ij,j->i",w,blocks,optimize=False)
        need(np.min(denom)>0,"empty resample")
        if period=="all":
            same([blocks[0],blocks[-1]],[109,93],"calendar margins")
        centered=y[k]-y[k].mean(0)
        scores={}
        samples={}
        for i,model in enumerate(MODELS):
            for j,seed in enumerate(RUNS):
                e=err[i,j,k]
                est=e+y[k]
                est-=est.mean(0)
                rmse=np.sqrt(np.mean(e**2,axis=0))
                mae=np.mean(abs(e),axis=0)
                r=np.sum(centered*est,axis=0)/np.sqrt(np.sum(centered**2,axis=0)*np.sum(est**2,axis=0))
                key=(task,period,model,seed)
                for h in range(3):
                    row=ref[key+(str(h+1),)]
                    same([n,rmse[h],mae[h],r[h]],[float(row[x]) for x in ("n","rmse","mae","r")],"continuous metrics",1e-8)
                scores[model,seed]=np.r_[rmse,rmse.mean()]
                same(rmse.mean(),float(means[key]["rmse_mean3"]),"mean3",1e-9)
                sse=np.column_stack([np.bincount(b,weights=x*x,minlength=157) for x in e.T])
                draw=np.sqrt(np.einsum("ij,jk->ik",w,sse,optimize=False)/denom[:,None])
                samples[model,seed]=np.column_stack([draw,draw.mean(1)])
        for model in MODELS[:-1]:
            for seed in RUNS:
                d=(MODELS[-1],seed)
                c=(model,seed)
                delta=scores[d]-scores[c]
                lo,hi=np.quantile(samples[d]-samples[c],[.025,.975],axis=0)
                for h,label in enumerate(("1","2","3","mean3")):
                    z=cis[task,period,d[0],model,seed,label]
                    same([n,157,np.count_nonzero(blocks),5000,20261223],
                         [int(z[x]) for x in ("n","blocks_total","blocks_with_data","draws","rng_seed")],"CI design")
                    same([delta[h],lo[h],hi[h]],[float(z[x]) for x in ("delta_rmse","ci025","ci975")],"paired bootstrap",1e-8)
                if period=="all" and seed=="ensemble" and model in MODELS[3:-1]:
                    print(task,"dynamic minus",model,"nT %.6f [%.6f, %.6f]"%(delta[-1],lo[-1],hi[-1]))


def run():
    refs=tab("metrics","target period model seed h")
    means=tab("mean3","target period model seed")
    cis=tab("paired_ci","target period left right seed h")
    alerts=tab("alerts","target model seed")
    training=tab("training","target model seed")
    records=rows(POL/"tables/events.csv")
    ledger=defaultdict(list)
    for r in rows(POL/"tables/alert_ledger.csv"):
        ledger[r["target"],r["model"],r["seed"]].append(r)
    same(list(map(len,[refs,means,cis,alerts,training,ledger,records])),[768,256,896,64,40,64,209],"record counts")
    ids=np.random.default_rng(20261223).integers(157,size=(5000,157))
    w=np.zeros((5000,157))
    np.add.at(w,(np.arange(5000)[:,None],ids),1)
    graph=None
    for task in ("dst","ae"):
        audit=check_source(task,training)
        with np.load(OUT/f"{task}_evidence.npz",allow_pickle=False) as z:
            same(z["indices"],IX,"forecast start indices")
            same(z["t_start"],GRID[IX],"time UTC")
            same(z["models"],MODELS,"models")
            same(z["seeds"],SEEDS,"seeds")
            now=(z["nodes"],z["edges"],audit["mask_sha256"])
            if graph is not None:
                for x,y in zip(graph,now):
                    same(x,y,"shared observed graph")
            graph=now
            need(len(z["left"])==0,"unexpected left-censored candidates")
            err=z["errors"]
            need(np.isfinite(err).all(),"nonfinite errors")
            v,y=reconstruct(task,err[0,0])
            ready=z["ready"]
            support=history(task,v,ready,z["events"],records)
            signal=z["signals"]
        err=np.concatenate((err,err.mean(axis=1,keepdims=True)),axis=1)
        for i,m in enumerate(MODELS):
            for j,s in enumerate(RUNS):
                pred=err[i,j]+y
                fired=pred<=-50 if task=="dst" else pred>=500
                same(fired,signal[i,j],"forecast threshold bits")
                alarms(task,m,s,ready,fired,support,alerts[task,m,s],ledger[task,m,s])
        metrics(task,y,err,w,refs,means,cis)
        del err,signal
    print("PASS 768 metrics, 256 mean3, 896 paired intervals, 64 gates and",sum(map(len,ledger.values())),"ledger rows")
    print("Sources polar/outputs and tables, basdata/omni_yearly, aecheck/scalar. No targets saved.")


if __name__=="__main__":
    run()
