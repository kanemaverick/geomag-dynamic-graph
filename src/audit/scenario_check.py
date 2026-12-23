"""Read-only checks shared by additional frozen WDC information scenarios."""
import csv
import hashlib
import json
import zipfile

import numpy as np

from common_alerts import (ROOT, GRID, IX, N, SEEDS, REG, GRAPHS, DYN, ID, LIMITS, need,
                           same, dispatch, match, count, contrast, summary)

RUNS = ("42","123","456","ensemble")


def rows(d, name):
    with (d/"tables"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def stamp(t):
    return str(GRID[0]+np.timedelta64(int(t),"h"))+":00Z"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frozen(d):
    hashes = json.loads((d/"checksums.json").read_bytes())
    for name, code in hashes.items():
        p = (d/name).resolve()
        need(d in p.parents and digest(p)==code, "archive checksum "+name)
    need({"outputs/dst_evidence.npz","outputs/regular.npz","tables/versus_regular.csv",
          "tables/alert_ledger.csv","tables/events.csv"} <= set(hashes), "digest coverage")


def issues(d, codes, flags, gate, events, regular_flags):
    ledger = {}
    for row in rows(d,"alert_ledger"):
        k = int(float(row["threshold_nT"])),row["model"],row["seed"]
        ledger.setdefault(k,[]).append(row)
    summaries = {(int(float(r["threshold_nT"])),r["model"],r["seed"]):r for r in rows(d,"alerts")}
    catalog = rows(d,"events")
    need(len(catalog)==sum(map(len,events)), "event count")
    audit_codes = codes.copy()
    if d.name=="blind" and any(k[1]=="regular_dynamic_obs" for k in ledger):
        audit_codes.append("regular_dynamic_obs")
    need(set(summaries)==set(ledger) and len(ledger)==8*len(audit_codes), "alarm run count")
    for j,q in enumerate(LIMITS):
        ev = events[j]
        records = [r for r in catalog if float(r["threshold_nT"])==q]
        need([(r["event_start_utc"],r["event_end_utc"]) for r in records]==
             [(stamp(e),stamp(e+1)) for e in ev],"event UTC")
        eligible = set(IX[gate[j]])
        complete = 0
        for e,r in zip(ev,records):
            leads = [str(h) for h in (1,2,3) if e-h in eligible]
            need(r["possible_leads_to_end_h"]=="|".join(leads) and
                 int(r["opportunities"])==len(leads)>0, "event opportunities")
            complete += len(leads)==3
        for m,code in enumerate(audit_codes):
            for s,seed in enumerate(RUNS):
                key = q,code,seed
                signal = flags[j,m,s] if m<len(codes) else regular_flags[j,s]
                sent = dispatch(IX,signal.any(axis=1),gate[j] if d.name=="latency" else None)
                pairs = match(sent,ev)
                expected = {stamp(e) for e in ev if e not in pairs.values()}
                r = ledger[key]
                out = [a for a in r if a["alert_id"]]
                missed = [a for a in r if not a["alert_id"]]
                need(len(out)==len(sent) and len(missed)==len(expected) and
                     {a["event_start_utc"] for a in missed if a["outcome"]=="miss"}==expected, "misses")
                for i,(t,a) in enumerate(zip(sent,out),1):
                    need(int(a["alert_id"])==i and a["t_start_utc"]==stamp(t) and
                         a["issue_end_utc"]==stamp(t+1), "issue UTC")
                    need(int(a["first_forecast_crossing_h"])==signal[t-IX[0]].argmax()+1,"first horizon")
                    need(int(a["same_hour_late"])==int(t in ev and t not in pairs),"same-hour late")
                    if t in pairs:
                        e = pairs[t]
                        need(a["outcome"]=="hit" and a["event_start_utc"]==stamp(e) and
                             a["event_end_utc"]==stamp(e+1) and int(a["lead_to_end_h"])==e-t and
                             int(a["lead_to_start_h"])==e-t-1,"paired event UTC")
                    else:
                        need(a["outcome"]=="false_alarm" and not a["event_end_utc"],"false alarm")
                obs = count(d.name,code,q,ev,sent)
                a = summaries[key]
                same([int(a[k]) for k in ("alerts","hits","false_alarms","hits_lead_end_1",
                     "hits_lead_end_2","hits_lead_end_3")],
                     [obs[k] for k in ("alerts","hits","false_alarms","h1","h2","h3")],"published gate")
                flag = signal.any(axis=1)
                rises = flag & ~np.r_[False,flag[:-1]]
                triggers = int(np.sum(gate[j] & (flag if d.name=="latency" else rises)))
                same([int(a[k]) for k in ("eligible_issue_hours","trigger_hours","suppressed","events_all",
                     "events_complete","late_false_alarms","positive_lead_start","prediction_positive_hours","prediction_rises")],
                     [len(eligible),triggers,triggers-len(sent),len(ev),complete,len(set(sent)&set(ev)),
                      obs["early"],flag.sum(),rises.sum()],"trigger statistics")
                need(abs(float(a["far"])-obs["false_alarms"]/len(sent))<1e-12 if sent else a["far"]=="NA","FAR")
    print("PASS",d.name,"two event lists,",len(ledger),"original alarm sets,",sum(map(len,ledger.values())),"ledger rows")


def check_arrays(d,dst,y,events):
    with np.load(d/"outputs/dst_evidence.npz",allow_pickle=False) as z:
        same(z["indices"],IX,"common origins")
        same(z["t_start"],GRID[IX],"clock")
        same(z["seeds"],SEEDS,"seed order")
        codes = list(z["models"])
        need(len(set(codes))==8 and tuple(codes[-4:])==GRAPHS,"models")
        errors, flags, gate = z["errors"], z["signals"], z["ready"]
        need(errors.shape==(8,4,N,3) and np.isfinite(errors).all() and np.min(errors)>=0, "absolute errors")
        need(flags.dtype==bool and flags.shape==(2,8,4,N,3) and not (flags[1]&~flags[0]).any(),"signals")
        # Necessary consistency constraints, without assigning signs or recovering predictions.
        need((errors[:,3]<=errors[:,:3].mean(axis=1)+1e-10).all(), "ensemble absolute error bound")
        for j,q in enumerate(LIMITS):
            same(z["events"+str(j)],events[j],"event identities")
            need((~flags[j] | (y-errors<=q+1e-10)).all() and
                 (flags[j] | (y+errors>=q-1e-10)).all(),"error/threshold consistency")
        if d.name=="latency":
            for j,q in enumerate(LIMITS):
                clear = np.all(dst[IX[:,None]-np.arange(1,25)]>q,axis=1)
                same(gate[j],clear,"lagged eligibility")
            persist = dst[IX-1,None]
            same(errors[0,-1],abs(persist-y),"lagged persistence")
            same(flags[:,0,-1],np.array([np.broadcast_to(persist<=q,y.shape) for q in LIMITS]),"lagged flags")
        else:
            need(d.name=="blind" and gate.all(),"observational gate not allowed")
            cfg=json.loads((d/"outputs/dst_config.json").read_bytes())
            center=cfg["stats"]["center"]
            with zipfile.ZipFile(ROOT/"model/offline_dst.zip") as pack:
                train=json.loads(pack.read("preprocessing.json"))
            same([center,cfg["scale_nT"]],train["stats"]["global"][0],"training mean, scale vs QC pack",1e-6)
            same(cfg["stats"]["global"][:2],[[0.,1.],[0.,1.]],"disabled channels")
            for run in range(4):
                same(errors[0,run],np.abs(y-center),"training mean baseline",1e-10)
                for j,q in enumerate(LIMITS):
                    need((flags[j,0,run]==(center<=q)).all(),"training mean threshold")
            with np.load(ROOT/"latency/outputs/dst_evidence.npz",allow_pickle=False) as lag:
                for k in ("nodes","edges","indices","t_start","events0","events1"):
                    same(z[k],lag[k],"blind vs delayed "+k)
            print("PASS blind baseline in nT, training scale, disabled-channel constants and graph counts")
        for j in range(2):
            need(z["left"+str(j)].size==0 and (dst[:24]>LIMITS[j]).all(), "left boundary")
        need((z["edges"] <= z["nodes"].astype(int)*(z["nodes"].astype(int)-1)//2).all(),"graph sizes")
        moments = z["moments"]
    return codes, errors, flags, gate, moments


def provenance(d,codes):
    out = d/"outputs"
    cfg = json.loads((out/"dst_config.json").read_bytes())
    a = json.loads((out/"dst_audit.json").read_bytes())
    remote = json.loads((ROOT/"model/logs/provenance.json").read_bytes())["remote_qc_file"]
    need(cfg["input_sha256"]==remote and cfg["plan_sha256"]==digest(d/(d.name+"-plan.md")), "frozen inputs")
    need(cfg["outputs_nT"] and cfg["model_order"]==codes and cfg["target"]=="dst", "nT models")
    if d.name=="blind":
        need(codes[:3]==["train_mean","ridge_sw","mlp_sw"] and np.isfinite(cfg["scale_nT"])
             and cfg["scale_nT"]>0 and a["dst_delay_hours"] is None, "blind target scale")
    else:
        need(cfg["scale_nT"]==1, "lagged target scale")
    need(cfg["training_last"]=="2021-12-31T23" and cfg["validation_last"]=="2022-12-31T23","split")
    for name,sha in cfg["source_sha256"].items():
        need(d in (d/name).resolve().parents and digest(d/name)==sha,"frozen code")
    need(a["sha256"]==digest(out/"dst_evidence.npz") and
         a["issue_index_sha256"]==hashlib.sha256(IX.astype("<i8").tobytes()).hexdigest(),"output fingerprints")
    need(a["n_windows"]==N and a["matched_targets"] and a["changed_predictions"]==0 and
         a["issue_mask_without_future_labels_verified"] and a["alert_inputs_invariant"], "recorded probes")
    same([a["counterfactual_forecasts"],a["counterfactual_alert_ledgers"],a["pairwise_checked"]],
         [18*N,64,12*68*67//2],"perturbation log counts")
    need(a["history_disabled"]==(d.name=="blind") and
         (d.name=="blind" or a["dst_delay_hours"]==1), "information set")
    logs = [json.loads(b) for b in (out/"dst_elapsed.jsonl").read_bytes().splitlines()]
    weights = json.loads((out/"dst_frozen.json").read_bytes())
    training = {(r["model"],r["seed"]):r for r in rows(d,"training")}
    g, = (a for a in logs if a["event"]=="SPLIT")
    same([g[k] for k in ("train_n","val_n","train_last_target","val_first_input","val_last_target")],
         [87610,8698,87671,87672,96431],"isolated segments")
    need(logs[-1]["event"]=="FROZEN" and len(training)==20, "training history")
    total = 0
    for seed in SEEDS:
        initial = set()
        for model in codes[2:]:
            log = [r for r in logs if r.get("seed")==seed and r.get("model")==model]
            row = training[model,str(seed)]
            start, = (r for r in log if r["event"]=="START")
            end, = (r for r in log if r["event"]=="COMPLETE")
            epochs = [r for r in log if r["event"]=="EPOCH"]
            best, pick = np.inf, 0
            for j,e in enumerate(epochs,1):
                score = sum(e["val_rmse_h"])/3
                better = score<best-1e-5
                need(j==e["epoch"] and abs(score-e["val_rmse_mean3"])<1e-9 and
                     better==e["improved"],"validation log")
                if better:
                    best,pick = score,j
            need(end["best_epoch"]==pick==int(row["best_epoch"]) and
                 len(epochs)==min(pick+9,30)==int(row["epochs"]) and
                 abs(best-float(row["val_rmse_mean3"]))<1e-8, "checkpoint")
            need(weights[f"dst_{model}_{seed}.npz"]==end["sha256"]==row["weight_sha256"], "weights")
            if model in GRAPHS:
                initial.add(start["init_sha256"])
                need(start["num_params"]==int(row["params"])==91387, "network")
            total += len(epochs)
        need(len(initial)==1,"graph initialization")
    print("PASS",d.name,"source fingerprints, recorded probes, 18 fits,",total,"epochs")


def scores(d,codes,errors,y,moments,ref,plan):
    # Point estimates and all draws use the same code. Row zero is the full test.
    periods = ("all","2023","2024")
    hlabels = ("1","2","3","mean3")
    blocks,weights,_ = plan
    counts = np.bincount(blocks)
    block_rows = rows(d,"blocks")
    same([int(r["n"]) for r in block_rows],counts,"calendar sizes")
    for i,r in enumerate(block_rows):
        need(int(r["block"])==i and r["start_utc"]==stamp(168*i) and
             r["end_exclusive_utc"]==stamp(min(168*(i+1),len(GRID))), "calendar clock")
    metrics = rows(d,"metrics")
    paired = rows(d,"paired_ci")
    changes = rows(d,"versus_regular")
    need(len(metrics)==288 and len(changes)==108 and len(paired)>0,"period coverage")
    need({(r["period"],r["h"]) for r in changes if r["model"]=="dynamic_minus_identity"}==
         {(t,h) for t in periods for h in hlabels},"graph comparison coverage")
    need({(r["period"],r["h"],r["seed"]) for r in paired if r["left"]==DYN and r["right"]==ID}==
         {(t,h,s) for t in periods for h in hlabels for s in RUNS},"within-scenario comparisons")
    need(len({(r["period"],r["model"],r["h"]) for r in changes})==108,"unique comparisons")
    need(len({(r["period"],r["model"],r["seed"],r["h"]) for r in metrics})==288,"unique scores")
    for j,t in enumerate(periods):
        keep = np.ones(N,bool) if t=="all" else GRID[IX].astype("datetime64[Y]")==np.datetime64(t)
        b = blocks[keep]
        n = np.bincount(b,minlength=105)
        w = np.vstack([np.ones(105),weights])
        denom = np.einsum("ij,j->i",w,n,optimize=False)
        need((denom>0).all(),"empty period draw")

        def curve(e):
            sse = np.stack([np.bincount(b,weights=x**2,minlength=105) for x in e.T],axis=1)
            z = np.sqrt(np.einsum("ij,jh->ih",w,sse,optimize=False)/denom[:,None])
            return np.column_stack([z,z.mean(axis=1)])

        results = {(m,s):curve(errors[i,k,keep]) for i,m in enumerate(codes) for k,s in enumerate(RUNS)}
        original = {m:curve(ref[i,keep]) for i,m in enumerate(REG)}
        truth = y[keep]
        total = ((truth-truth.mean(axis=0))**2).sum(axis=0)
        for r in (r for r in metrics if r["period"]==t):
            m,s = r["model"],r["seed"]
            i,k,h = codes.index(m),RUNS.index(s),int(r["h"])-1
            e = errors[i,k,keep,h]
            yy,ye,ee,cor,rms,mae = moments[i,k,j,:,h]
            same(yy,total[h],"truth moment",1e-4)
            measured = [len(e),np.sqrt(np.mean(e**2)),e.mean()]
            same(measured,[float(r[a]) for a in ("n","rmse","mae")],"RMSE/MAE",1e-8)
            same(measured[1:],[rms,mae],"recorded moments",1e-8)
            if d.name=="blind" and i==0:
                need(r["r"]=="NA","constant")
            else:
                cc = (yy+ye)/np.sqrt(yy*(yy+2*ye+ee))
                same([cc,cor],[float(r["r"])]*2,"correlation from moments",1e-8)
        for r in (r for r in paired if r["period"]==t):
            s,h = r["seed"],hlabels.index(r["h"])
            delta = results[r["left"],s][:,h]-results[r["right"],s][:,h]
            same([int(r[k]) for k in ("n","blocks_total","blocks_with_data","draws","rng_seed")],
                 [len(b),105,(n>0).sum(),5000,20261223],"paired design")
            same(summary(delta),[float(r[k]) for k in ("delta_rmse","ci025","ci975")],"paired RMSE",1e-8)
        for r in (r for r in changes if r["period"]==t):
            m,h = r["model"],hlabels.index(r["h"])
            if m=="dynamic_minus_identity":
                a = results[DYN,"ensemble"]-results[ID,"ensemble"]
                c = original[DYN]-original[ID]
            else:
                need(r["regular_model"]==REG[codes.index(m)],"reference model")
                a,c = results[m,"ensemble"],original[r["regular_model"]]
            same([len(b),a[0,h],c[0,h],*summary(a[:,h]-c[:,h])],
                 [float(r[k]) for k in ("n","rmse_or_contrast","regular_rmse_or_contrast","delta","ci025","ci975")],
                 "versus_regular "+m,1e-8)
    print("PASS",d.name,len(metrics),"scores (r via moments),",len(paired),"paired CIs,",
          len(changes),"versus_regular including all 12 dynamic_minus_identity rows")


def verify(scenario,dst,y,events,signals,err,plan,base):
    d = ROOT/scenario
    frozen(d)
    codes,errors,flags,gate,moments = check_arrays(d,dst,y,events)
    provenance(d,codes)
    with np.load(d/"outputs/regular.npz",allow_pickle=False) as z:
        same(z["indices"],IX,"regular indices")
        same(z["regular_models"],REG,"regular codes")
        need(str(z["source_sha256"])==digest(ROOT/"model/final_test/predictions_test.csv.gz"),"regular archive")
        same(z["absolute_errors"],err,"regular ensemble absolute error")
        same(z["signals"],signals[:,-1],"regular dynamic threshold bits")
    print("PASS",scenario,"regular archive matches source, exact absolute errors and bits")
    issues(d,codes,flags,gate,events,signals[:,-1])
    scores(d,codes,errors,y,moments,err,plan)
    effect = contrast(plan,errors[:,-1],codes)
    r, = (r for r in rows(d,"versus_regular") if r["period"]=="all" and
          r["model"]=="dynamic_minus_identity" and r["h"]=="mean3")
    same(summary(effect-base),[float(r[k]) for k in ("delta","ci025","ci975")],"graph effect change",1e-9)
    return codes,flags,effect
