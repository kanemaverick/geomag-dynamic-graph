#!/usr/bin/env python3
"""Read-only lead-time replay from two historical prediction tables. NumPy only."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = "model/final_test"
PRED = SOURCE + "/predictions_test.csv.gz"
HISTORY = "risk/predictions_test_2023_2024.csv.gz"
METHODS = ("gnn_dynamic_obs", "gnn_identity", "gnn_static_geo", "gnn_dynamic_perm",
           "nograph_station_gru", "mlp_dst_sw", "obrien_mcpherron_2000",
           "ridge_dst_sw", "persistence")
SEEDS = (42, 123, 456)
PRIMARY, COOL = "merge24", "cooldown3"
LEGACY = {PRIMARY:"warning_audit_frozen_24h", COOL:"warning_at_risk_3h_cooldown"}
START = datetime(2023,1,1,tzinfo=timezone.utc)
N = (365+366)*24
GRID = tuple((START+timedelta(hours=i)).strftime("%Y-%m-%dT%H") for i in range(N+1))
ISO = tuple(x+":00:00Z" for x in GRID)
ISSUES = np.arange(59,N-3)
BLOCK, B, SEED = 14*24, 5000, 20261223
K = (N+BLOCK-1)//BLOCK


def require(ok,message):
    if not ok:
        raise ValueError(message)


def records(file):
    opener = gzip.open if file.suffix==".gz" else open
    with opener(file,"rt",newline="",encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def load(root):
    # The columns of other forecasts, risk labels and eligibility flags are never used.
    dst = []
    for t,r in enumerate(records(root/HISTORY)):
        require(t<N and r["time_start_utc"]==ISO[t] and r["time_end_utc"]==ISO[t+1],
                "history UTC")
        dst.append(float(r["dst_t"]))
    dst = np.array(dst)
    require(len(dst)==N and np.isfinite(dst).all(),"history incomplete")
    print("UTC history",N,"hours, minimum first 59 h",dst[:59].min(),"<-",HISTORY)
    positions = {ISO[t]:int(t) for t in ISSUES}
    models = {m:i for i,m in enumerate(METHODS)}
    cube = np.full((len(METHODS),len(SEEDS),len(ISSUES),3),np.nan)
    for r in records(root/PRED):
        t = positions[r["time_utc"]]
        i,s = models[r["model"]], SEEDS.index(int(r["seed"]))
        cell = cube[i,s,t-59]
        require(np.isnan(cell[0]),"duplicate model, seed or hour")
        require(all(float(r[key])==dst[t+h] for h,key in
                    enumerate(("obs_t","obs_h1","obs_h2","obs_h3"))),"target shifted")
        cell[:] = float(r["pred_h1"]),float(r["pred_h2"]),float(r["pred_h3"])
        require(math.isfinite(cell[0]),"nonfinite prediction")
    require(np.isfinite(cube).all(),"forecast grid incomplete")
    mean = cube.mean(axis=1)
    # The archived warning evaluator casts the three-seed mean to float32.
    signal = mean.astype(np.float32).min(axis=2)
    for q in (-50,-100):
        require(np.array_equal(mean.min(axis=2)<=q,signal<=q),"threshold precision changed")
    print("Verified 9 x 3 x",len(ISSUES),"UTC labels and 3 targets, float32 triggers agree <-",PRED)
    return dst,signal


def timeline(obs,q):
    # Run length of strictly quiet observations through t, inclusive.
    ready = np.zeros(len(obs),dtype=bool)
    run = 0
    events = []
    for i,value in enumerate(obs):
        if np.isfinite(value) and value<=q and run>=24:
            events.append(i)
        run = run+1 if np.isfinite(value) and value>q else 0
        ready[i] = run>=24
    return np.array(events,dtype=int),ready


def group(trigger,protocol):
    groups = []
    for v in trigger:
        t = int(v)
        if protocol==COOL:
            if not groups or t-groups[-1][0]>=3:
                groups.append([t])
        elif not groups or t-groups[-1][-1]>24:
            groups.append([t])
        else:
            groups[-1].append(t)
    return groups


def match(episodes,events):
    # Invert the event windows. Visit alerts in time order. A chain may
    # span several event windows, but is spent after its first valid hit.
    index = defaultdict(list)
    for j,e in enumerate(events):
        for h in (3,2,1):
            index[int(e)-h].append(j)
    lead = np.zeros(len(events),dtype=int)  # 0 is internal only, exported as blank
    matches = []
    for ep in episodes:
        result = next(((j,t) for t in ep for j in index[t] if not lead[j]),None)
        if result is not None:
            j,t = result
            lead[j] = int(events[j])-t
        matches.append(result)
    return lead,matches


def opportunities(issues,eligible,events,issued):
    # Labels are a property of the observed timeline, never of unused events.
    eligible_hours = issues[eligible]
    positives = {int(e)-h for e in events for h in (1,2,3)}
    y = np.array([int(t) in positives for t in eligible_hours],dtype=bool)
    yes = np.isin(eligible_hours,issued)
    require(yes.sum()==len(issued),"issue outside eligible hours")
    return eligible_hours,y,yes


def event_stats(lead):
    return (lead>0).astype(int),(lead>=2).astype(int),np.maximum(lead-1,0)


def exact(a,b):
    # Conditional exact two-sided binomial test on discordant pairs.
    n = int(a+b)
    if not n:
        return 1.
    return min(1.,2*sum(math.comb(n,k) for k in range(int(min(a,b))+1))/2**n)


def difference(x,y):
    row = {"both_hit":int(((x>0)&(y>0)).sum()),
           "both_dyn_earlier":int(((x>y)&(y>0)).sum()),
           "both_ref_earlier":int(((y>x)&(x>0)).sum()),
           "both_equal":int(((x==y)&(x>0)).sum())}
    for label,u,v in zip(("I","E","T"),event_stats(x),event_stats(y)):
        if label=="T":
            row.update(T_dyn_more=int((u>v).sum()),T_ref_more=int((u<v).sum()),
                       T_equal=int((u==v).sum()),T_net_total_h=int((u-v).sum()))
        else:
            for a,b in ((1,0),(0,1),(1,1),(0,0)):
                row[f"{label}_{a}{b}"] = int(((u==a)&(v==b)).sum())
            plus,minus = row[label+"_10"],row[label+"_01"]
            row[label+"_discordant"] = plus+minus
            row[label+"_exact_p"] = exact(plus,minus)
    return row


def tally(hours,values=None):
    return np.bincount(np.asarray(hours,dtype=int)//BLOCK,weights=values,minlength=K).astype(np.int64)


def weights():
    draws = np.random.default_rng(SEED).integers(K,size=(B,K))
    counts = np.array([np.bincount(r,minlength=K) for r in draws])
    return np.vstack([np.ones(K,dtype=int),counts])


def ratio(num,den):
    return np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)


def interval(row,label,series):
    row[label] = series[0]
    valid = series[1:][np.isfinite(series[1:])]
    lo,hi = np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
    row[label+"_lo"] = lo
    row[label+"_hi"] = hi
    row[label+"_B"] = len(valid)


def rates(blocks,w):
    # Row 0 samples every calendar block exactly once.
    totals = {k:w@v for k,v in blocks.items()}
    ratios = {"I":("hits","events"),"E":("early","events"),"T_h":("advance_h","events"),
              "L_hit_h":("lead_h","hits"),"FAR":("false","alerts"),
              "FPR":("fp_hours","negative_hours")}
    return {k:ratio(totals[a],totals[b]) for k,(a,b) in ratios.items()}


def ledger(base,episodes,matches,events,lead):
    rows = []
    for k,(ep,m) in enumerate(zip(episodes,matches),1):
        j,t = m if m is not None else (None,None)
        rows.append(dict(base,record_type="ALERT_HIT" if m is not None else "ALERT_FALSE_ALARM",
                         alert_id=k,alert_start_utc=GRID[ep[0]],alert_end_utc=GRID[ep[-1]],
                         alert_n_hours=len(ep),alert_block=ep[0]//BLOCK+1,
                         trigger_match_utc=GRID[t] if t is not None else "",
                         event_id=j+1 if j is not None else None,
                         event_time_utc=GRID[events[j]] if j is not None else "",
                         lead_h=int(lead[j]) if j is not None else None))
    for j in np.flatnonzero(lead==0):
        rows.append(dict(base,record_type="EVENT_MISS",alert_id=None,alert_start_utc="",
                         alert_end_utc="",alert_n_hours=0,alert_block=None,trigger_match_utc="",
                         event_id=j+1,event_time_utc=GRID[events[j]],lead_h=None))
    return rows


def score(dst,signal,threshold,protocol,events,ready,w,tables):
    base = dict(protocol=protocol,threshold_nT=threshold)
    eligible = (ready if protocol==COOL else dst>threshold)[ISSUES]
    leads,by_method = {},{}
    wide = []
    for i,model in enumerate(METHODS):
        key = dict(base,model=model)
        trigger = ISSUES[eligible & (signal[i]<=threshold)]
        episodes = group(trigger,protocol)
        lead,matched = match(episodes,events)
        leads[model] = lead
        I,E,T = event_stats(lead)
        alerts = [ep[0] for ep in episodes]
        false = [ep[0] for ep,m in zip(episodes,matched) if m is None]
        require(sum(I)+len(false)==len(alerts),"alert total")
        tables["ledger.csv"].extend(ledger(key,episodes,matched,events,lead))
        counts = dict(events=tally(events),hits=tally(events,I),early=tally(events,E),
                      advance_h=tally(events,T),lead_h=tally(events,lead),
                      alerts=tally(alerts),false=tally(false),
                      negative_hours=tally([]),fp_hours=tally([]))
        if protocol==COOL:
            hours,y,issued = opportunities(ISSUES,eligible,events,alerts)
            counts["negative_hours"] = tally(hours[~y])
            counts["fp_hours"] = tally(hours[~y & issued])
            if i==0:
                wide = [dict(base,input_start_utc=ISO[t],release_utc=ISO[t+1],
                             block=t//BLOCK+1,crossing_next_3h=int(label)) for t,label in zip(hours,y)]
            for row,yes in zip(wide,issued):
                row[model] = int(yes)
        for b in range(K):
            block = dict(key,block=b+1,start_utc=ISO[b*BLOCK],stop_exclusive_utc=ISO[min(N,(b+1)*BLOCK)])
            for col,arr in counts.items():
                block[col] = None if protocol==PRIMARY and col in ("negative_hours","fp_hours") else arr[b]
            tables["blocks.csv"].append(block)
        sample = rates(counts,w)
        by_method[model] = sample
        result = dict(key,n_events=len(events),hits=int(I.sum()),misses=int(len(events)-I.sum()),
                      early=int(E.sum()),advance_total_h=int(T.sum()),
                      lead_1h=int((lead==1).sum()),lead_2h=int((lead==2).sum()),lead_3h=int((lead==3).sum()),
                      lead_median_h=np.median(lead[lead>0]) if I.any() else None,
                      n_raw_triggers=len(trigger),n_alerts=len(alerts),false_alarms=len(false),
                      n_at_risk_hours=len(hours) if protocol==COOL else None,
                      positive_hours=int(y.sum()) if protocol==COOL else None,
                      negative_hours=int((~y).sum()) if protocol==COOL else None,
                      fp_hours=int((~y & issued).sum()) if protocol==COOL else None)
        for label,v in sample.items():
            interval(result,label,v)
        tables["summary.csv"].append(result)
    tables["cooldown_hours.csv.gz"].extend(wide)
    for j,t in enumerate(events):
        row = dict(base,event_id=j+1,event_start_utc=ISO[t],event_end_utc=ISO[t+1],block=t//BLOCK+1)
        row.update({model:int(lead[j]) or None for model,lead in leads.items()})
        tables["lead_events.csv"].append(row)
    dyn = METHODS[0]
    for ref in METHODS[1:]:
        row = dict(base,dynamic=dyn,reference=ref,n_events=len(events))
        row.update(difference(leads[dyn],leads[ref]))
        for label in ("I","E","T_h","FAR","FPR"):
            interval(row,"delta_"+label,by_method[dyn][label]-by_method[ref][label])
        tables["paired.csv"].append(row)


def replay(root):
    dst,signal = load(root)
    require(np.all(dst[:24]>-50),"unresolved left boundary")
    tables = defaultdict(list)
    w = weights()
    for q,n in ((-50,50),(-100,17)):
        events,ready = timeline(dst,q)
        require(len(events)==n and all(e-3>=ISSUES[0] and e-1<=ISSUES[-1] for e in events),
                "events or evaluation support changed")
        for protocol in (PRIMARY,COOL):
            score(dst,signal,q,protocol,events,ready,w,tables)
    return tables,dst



def key(row):
    return (row["model"],int(float(row["threshold_nT"])))


def verify_originals(root,tables,dst):
    """Only called after all matching and estimation has finished."""
    src = root/SOURCE
    def same(value,expected,label):
        if expected is None or not math.isfinite(expected):
            require(value=="",label+" expected blank")
        else:
            require(value!="" and abs(float(value)-expected)<=1e-12,label+" mismatch")
    for protocol,stem in LEGACY.items():
        ref = {key(r):r for r in tables["summary.csv"] if r["protocol"]==protocol}
        for name in [stem+"_summary.csv"]+(["event_warnings.csv"] if protocol==PRIMARY else []):
            seen = set()
            for old in records(src/name):
                if old.get("mode","pre_upto_3h")!="pre_upto_3h":
                    continue
                if old.get("seed_basis","ensemble_mean_[42, 123, 456]")!="ensemble_mean_[42, 123, 456]":
                    continue
                if old.get("seed","ensemble")!="ensemble":
                    continue
                i = key(old)
                require(i not in seen and i in ref,"summary key")
                seen.add(i)
                new = ref[i]
                values = {col:new[col] for col in ("n_events","hits","misses","false_alarms",
                          "lead_median_h","lead_1h","lead_2h","lead_3h","n_at_risk_hours",
                          "n_raw_triggers","n_alerts")}
                values.update(n_merged_alerts=new["n_alerts"],n_raw_alert_hours=new["n_raw_triggers"],
                              pod=new["I"],lead_mean_h=new["L_hit_h"],
                              csi=new["hits"]/(new["n_events"]+new["false_alarms"]),
                              far=new["FAR"] if new["n_alerts"] else 0.)
                if name=="event_warnings.csv":
                    bins = [k for k in (1,2,3) if new[f"lead_{k}h"]]
                    values.update(quiet_pre_hours=24,merge_gap_hours=24,matched_alert_episodes=new["hits"],
                                  n_events_evaluable=new["n_events"],n_events_excluded_buffer=0,
                                  pod_evaluable=new["I"],miss_rate=1-new["I"],
                                  lead_min_h=min(bins) if bins else None,
                                  lead_max_h=max(bins) if bins else None)
                    for k in (1,2,3):
                        values[f"lead_counts_{k}h"] = new[f"lead_{k}h"]
                for field,value in values.items():
                    if field in old:
                        same(old[field],value,name+" "+str(i)+" "+field)
            require(seen==ref.keys(),"missing original summary")
            print("PASS",name,len(seen),"ensemble rows (zero-alert FAR: original 0, replay blank)")
        rows = [r for r in records(src/(stem+"_ledger.csv")) if r.get("mode","pre_upto_3h")=="pre_upto_3h"]
        covered = {key(r) for r in rows}
        require(len(covered)==(8 if protocol==PRIMARY else 16),"unexpected model coverage")
        lookup = dict(zip(GRID,dst))
        def identity(r,old):
            def num(k):
                return None if r[k] in ("",None) else float(r[k])
            event = r["event_time_utc"]
            if old:
                same(r["event_obs_nT"],lookup.get(event),"event observation")
            fields = (key(r),r["record_type"],num("alert_id"),num("event_id"),event,num("lead_h"))
            if protocol==COOL:
                return fields+(r["alert_issue_utc" if old else "alert_start_utc"],)
            return fields+(r["alert_start_utc"],r["alert_end_utc"],num("alert_n_hours"),r["trigger_match_utc"])
        matched = [r for r in tables["ledger.csv"] if r["protocol"]==protocol and key(r) in covered]
        require(Counter(identity(r,True) for r in rows)==Counter(identity(r,False) for r in matched),
                stem+" ledger mismatch")
        print("PASS",stem+"_ledger.csv",len(rows),"records,",len(covered)//2,
              "methods; reconstructed others:",", ".join(m for m in METHODS if (m,-50) not in covered))


def encode(rows):
    def cell(v):
        if isinstance(v,(float,np.floating)):
            return format(v,".12g") if math.isfinite(v) else ""
        return v
    out = io.StringIO(newline="")
    writer = csv.writer(out,lineterminator="\n")
    header = list(rows[0])
    writer.writerow(header)
    for row in rows:
        writer.writerow([cell(row[k]) for k in header])
    return out.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE.parent,help="evidence directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify",action="store_true",help="read-only comparison to delivered tables")
    group.add_argument("--output",type=Path,help="new directory for six regenerated tables")
    parser.add_argument("--predictions-only",action="store_true",
                        help="skip comparison with historical summaries and ledgers")
    args = parser.parse_args()
    print("Python",sys.version.split()[0],"NumPy",np.__version__,"blocks",K,"B",B,"seed",SEED)
    for name in (PRED,HISTORY):
        print("SHA256",hashlib.sha256((args.root/name).read_bytes()).hexdigest(),name)
    tables,dst = replay(args.root)
    if not args.predictions_only:
        verify_originals(args.root,tables,dst)
    else:
        print("SKIP archived aggregate tables and ledgers")
    if args.output:
        args.output.mkdir(exist_ok=False,parents=True)
    for name,rows in sorted(tables.items()):
        content = encode(rows)
        if args.verify:
            prior = (args.root/"lead"/name).read_bytes()
            require((gzip.decompress(prior) if name.endswith(".gz") else prior)==content,
                    name+" differs from regenerated table")
        else:
            payload = gzip.compress(content,mtime=0) if name.endswith(".gz") else content
            with (args.output/name).open("xb") as f:
                f.write(payload)
        print("PASS" if args.verify else "WRITE",name,len(rows),"rows")
    print("All checks completed; no fitting.")


if __name__=="__main__":
    main()

