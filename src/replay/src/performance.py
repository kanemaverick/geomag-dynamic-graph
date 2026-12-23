"""Continuous-time discrimination and H2 issue ledger, using the fixed scoring plan."""
from __future__ import annotations
import os
import sys
import csv
import gzip
from pathlib import Path
from collections import Counter
from datetime import datetime,timedelta
import time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
from scores import T, LEGAL, OUT, REQUIRED
from y2005 import read_catalog, check, report, write_rows, label, SEED, NBOOT, ORIGIN, LIMIT

H2=(datetime(2005,7,1)-ORIGIN).days*1440
CAL_BLOCK=T//(7*1440)
B=int(CAL_BLOCK[-1])+1
NAMES=("S","activity")


def match_future(times,events):
    idx=np.searchsorted(events,times,side="right")
    delta=np.r_[events,10**9][idx]-times
    y=(delta>=1)&(delta<=15)
    return y.astype(np.int8),np.where(y,delta,-1),np.where(y,idx,-1)


def ordered(y,x,block):
    # Keep entire tied groups when adding a threshold, even under resampling.
    rank=np.argsort(-x,kind="stable")
    start=np.r_[0,np.flatnonzero(np.diff(x[rank]))+1]
    return y[rank].astype(np.int64),x[rank][start],block[rank],start


def precision_stats(order,block_weights,plot=False):
    y,threshold,b,g=order
    w=block_weights[b]
    group=np.add.reduceat(w,g)
    pos=np.add.reduceat(y*w,g)
    total=np.cumsum(group)
    tp=np.cumsum(pos)
    neg=group-pos
    fp=total-tp
    p,n=tp[-1],fp[-1]
    if p==0 or n==0:
        return np.full(3,np.nan)
    precision=tp/np.maximum(1,total)
    ap=np.sum(precision*pos)/p
    auc=np.sum(pos*(n-fp+neg*.5))/(p*n)
    stats=np.array([ap,p/(p+n),auc])
    if not plot:
        return stats
    # Lossless recall-change representation: all positive groups, last point before
    # each next recall change, and the lowest threshold. AP unchanged.
    changed=np.flatnonzero(pos>0)
    idx=np.unique(np.r_[0,changed,np.maximum(0,changed-1),len(group)-1])
    rows=[dict(threshold="",positive_added=0,selected=0,hits=0,recall=0.,precision=1.)]
    for i in idx:
        rows.append(dict(threshold=threshold[i],positive_added=pos[i],selected=total[i],hits=tp[i],
                         recall=tp[i]/p,precision=precision[i]))
    return stats,rows


def values(orders,w):
    s,base,auc=precision_stats(orders[0],w)
    a,base_a,auc_a=precision_stats(orders[1],w)
    s_common=precision_stats(orders[2],w)[0] if len(orders)>2 else s
    return np.array([s,base,s-base,auc,a,base_a,a-base_a,auc_a,s_common,s_common-a])


def annual(scores,eval_mask,y):
    use=eval_mask&np.isfinite(scores["S"])
    common=use&np.isfinite(scores["activity"])
    orders=[ordered(y[use],scores["S"][use],CAL_BLOCK[use]),
            ordered(y[common],scores["activity"][common],CAL_BLOCK[common])]
    if not np.array_equal(use,common):
        orders.append(ordered(y[common],scores["S"][common],CAL_BLOCK[common]))
    orig=values(orders,np.ones(B,dtype=int))
    for name,o in zip(NAMES,orders):
        _,pr=precision_stats(o,np.ones(B,dtype=int),True)
        write_rows("pr_"+name+".csv",pr)
    rng=np.random.default_rng(SEED)
    boot=np.empty((NBOOT,len(orig)))
    for k in range(NBOOT):
        boot[k]=values(orders,np.bincount(rng.integers(0,B,size=B),minlength=B))
        if (k+1)%1000==0:
            print("calendar bootstrap",k+1,flush=True)
    names=["S_ap","S_rate","S_ap_minus_rate","S_auc","activity_ap","activity_rate",
           "activity_ap_minus_rate","activity_auc","S_ap_common","S_minus_activity_ap"]
    rows=[]
    for j,name in enumerate(names):
        mask=use if j<4 else common
        val=boot[np.isfinite(boot[:,j]),j]
        lo,hi=np.percentile(val,[2.5,97.5])
        rows.append(dict(metric=name,estimate=orig[j],low=lo,high=hi,n=int(mask.sum()),positives=int(y[mask].sum()),
                         blocks=B,valid_draws=len(val),primary=int(j==2)))
    write_rows("annual.csv",rows)
    print("primary",rows[2],flush=True)
    blocks=[]
    for i in range(B):
        ix=CAL_BLOCK==i
        blocks.append(dict(block=i+1,start_utc=label(T[ix][0]),last_utc=label(T[ix][-1]),all_ticks=int(ix.sum()),
            legal=int((LEGAL&ix).sum()),eligible=int((use&ix).sum()),positive=int(y[use&ix].sum()),
            common=int((common&ix).sum())))
    write_rows("calendar_blocks.csv",blocks)


def predict(times,score,eligible,second,threshold):
    issue=[]
    for i in np.flatnonzero(eligible&second&(score>=threshold)):
        if not issue or times[i]-times[issue[-1]]>=15:
            issue.append(int(i))
    return issue


def safe(x,n):
    return float(x)/n if n else ""


def alarms(scores,eval_mask,y,lead,idx,events):
    second=T>=H2
    stats,issued,leadrows,registry,perday=[],[],[],[],[]
    for name in NAMES:
        score=scores[name]
        good=eval_mask&np.isfinite(scores["S"])&np.isfinite(score)
        training=good&~second
        threshold=np.quantile(score[training],.99,method="linear")
        fired=predict(T,score,good,second,threshold)
        onsets=set(np.flatnonzero(events>=H2))
        exposure=Counter(idx[good&second&(y==1)])
        detected={}
        for i in fired:
            if y[i]:
                check(idx[i] not in detected and idx[i] in onsets,"nonunique alarm")
                detected[idx[i]]=i
            issued.append(dict(method=name,time_utc=label(T[i]),score=score[i],threshold=threshold,
                 hit=int(y[i]),target_utc=label(events[idx[i]]) if y[i] else "",lead_min=lead[i] if y[i] else ""))
        for event in sorted(onsets):
            i=detected.get(event)
            registry.append(dict(method=name,event_utc=label(events[event]),opportunities=exposure[event],
                 hit=int(i is not None),issued_utc=label(T[i]) if i is not None else "",
                 lead_min=lead[i] if i is not None else ""))
        dcount=Counter(T[fired]//1440)
        for day in range(H2//1440,LIMIT//1440):
            perday.append(dict(method=name,date=label(day*1440)[:10],issues=dcount[day],
                evaluable=int((good&(T//1440==day)).sum())))
        hits=len(detected)
        false=len(fired)-hits
        leads=Counter(lead[i] for i in detected.values())
        leadrows.extend(dict(method=name,minutes=m,hits=leads[m]) for m in range(1,16))
        for kind,total in (("all",len(onsets)),("covered",len(exposure))):
            stats.append(dict(method=name,denominator=kind,h1_n=training.sum(),q99=threshold,
                h2_n=(good&second).sum(),triggers=(good&second&(score>=threshold)).sum(),issues=len(fired),
                hits=hits,false_alarms=false,events=total,misses=total-hits,POD=safe(hits,total),
                FAR=safe(false,len(fired)),CSI=safe(hits,total+false),
                daily_issues=safe(len(fired),(LIMIT-H2)//1440),
                median_lead_min=float(np.median(list(leads.elements()))) if hits else ""))
    for dest,rows in (("alarm_metrics",stats),("issues",issued),("lead_distribution",leadrows),
                      ("h2_events",registry),("daily_issues",perday)):
        write_rows(dest+".csv",rows)
    print("alarms",stats[0],stats[2],flush=True)


def time_series(cache,scores,valid,y,lead,idx,events):
    with gzip.open(OUT/"scores.csv.gz","wt",encoding="ascii",newline="",compresslevel=6) as f:
        w=csv.writer(f)
        w.writerow(["utc","legal","known_legal","eligible","y","lead_min","target_utc","S","activity"])
        for i,t in enumerate(T):
            w.writerow([label(t),int(LEGAL[i]),int(valid[i]),int(valid[i]&np.isfinite(scores["S"][i])),
                        int(y[i]) if valid[i] else "",int(lead[i]) if y[i] and valid[i] else "",
                        label(events[idx[i]]) if y[i] and valid[i] else "",
                        *[float(scores[k][i]) if valid[i] and np.isfinite(scores[k][i]) else "" for k in NAMES]])
    # No raw station values. Per-epoch aggregate suffices to reconstruct S and the benchmark.
    with gzip.open(OUT/"support.csv.gz","wt",encoding="ascii",newline="",compresslevel=6) as f:
        w=csv.writer(f)
        w.writerow(["utc","night_stations","night_pairs","night_edges","day_stations","day_pairs","day_edges",
                    "activity_p90","mlt_fallback_active"])
        for i in range(13,len(T)):
            w.writerow([label(T[i]),*[int(cache[k][i,0,r]) for r in (1,2) for k in ("sites","den","edges")],
                        float(cache["activity"][i]) if np.isfinite(cache["activity"][i]) else "",cache["fallback"][i]])
    opp=Counter(idx[(y==1)&valid&np.isfinite(scores["S"])])
    legal=Counter(idx[(y==1)&valid])
    write_rows("events.csv",[dict(event_utc=label(t),legal_windows=legal[i],score_windows=opp[i])
                             for i,t in enumerate(events)])
    info=dict(all_events=len(events),legal_events=len(legal),covered_events=len(opp),
              opportunities={int(k):int(v) for k,v in Counter(opp[i] for i in range(len(events))).items()},
              unknown_removed=int((LEGAL&~valid).sum()),unscored_legal=int((valid&~np.isfinite(scores["S"])).sum()),
              all_legal_positive_ticks=int(y[valid].sum()),seed=SEED,nboot=NBOOT)
    report("exposure.json",info)
    print("exposure",info,flush=True)


def main(path):
    with np.load(OUT/"cache.npz",allow_pickle=False) as z:
        cache={k:z[k] for k in z.files}
    scores=dict(S=cache["score"],activity=cache["ref"])
    events,gaps,active,rows,meta=read_catalog(path)
    report("catalog.json",meta)
    events=np.array(events,dtype=np.int64)
    known=LEGAL.copy()
    for lo,hi in gaps:
        known &= ~((T+15>=lo)&(T-180<hi))
    y,lead,idx=match_future(T,events)
    time_series(cache,scores,known,y,lead,idx,events)
    annual(scores,known,y)
    alarms(scores,known,y,lead,idx,events)


if __name__=="__main__":
    main(Path(sys.argv[1]))
