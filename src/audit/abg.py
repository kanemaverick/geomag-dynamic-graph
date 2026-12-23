#!/usr/bin/env python3
"""Read-only ABG audit from frozen forecast differences, UTC labels, and archive tables."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
DAYS=np.arange("2023-01-01","2025-01-01",dtype="datetime64[h]")
IX=np.arange(59,len(DAYS)-3)
T=DAYS[IX]
SEEDS=(42,123,456)
GPU="model/final_test/predictions_test.csv.gz"
HISTORY="risk/predictions_test_2023_2024.csv.gz"
GRAPH="extension/tables/full_2324_graph.csv.gz"
FROZEN="model/final_test/warning_audit_frozen_24h_summary.csv"


def check(ok,label):
    if not ok:
        raise ValueError(label)


def records(path):
    op=gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1<<20),b""):
            h.update(buf)
    return h.hexdigest()


def load(root,folder):
    import json,zipfile
    primary=json.loads((root/"model/logs/provenance.json").read_bytes())
    inputs={r["source"]:r["sha256"] for r in records(folder/"abg_sources.csv")}
    check(len(inputs)==11 and {GPU,"model/offline_dst.zip","hourly_qc.npz",
          "abg_deltas.csv","abg_replay.py"}<=set(inputs),"input list")
    for name,sha in inputs.items():
        if name=="hourly_qc.npz":
            check(sha in (primary["local_qc_file"],primary["remote_qc_file"]),"QC fingerprint")
        else:
            p=HERE/name if name=="abg_replay.py" else folder/name if name=="abg_deltas.csv" else root/name
            check((name.startswith("model/") or name in ("abg_deltas.csv","abg_replay.py"))
                  and ".." not in p.relative_to(p.anchor).parts and digest(p)==sha,"SHA-256 "+name)
    cov={r["code"]:r for r in records(root/"data/yearly_coverage_qc.csv") if r["code"]!="MEAN_ALL_68"}
    check(len(cov)==68 and not set(cov)&{"HER","HON","KAK","SJG"} and
          float(cov["ABG"]["2023"])==.9999 and float(cov["ABG"]["2024"])==0,"station coverage")
    roster=json.loads((root/"data/selected_stations.json").read_bytes())
    with zipfile.ZipFile(root/"model/offline_dst.zip") as z:
        cfg=json.loads(z.read("preprocessing.json"))
    check(roster["codes"]==cfg["station_order"]==list(cov) and
          set(roster["selection_policy"]["excluded_dst_stations"])=={"HER","HON","KAK","SJG"},"frozen IDs")
    stamps=[str(t)+":00:00Z" for t in DAYS]
    history=list(records(root/HISTORY))
    check([r["time_start_utc"] for r in history]==stamps,"full UTC hours")
    dst=np.array([float(r["dst_t"]) for r in history])
    check(np.isfinite(dst).all() and (dst[:24]>-50).all(),"complete event history")
    del history
    y=dst[IX[:,None]+np.arange(1,4)]
    gpu=np.full((len(IX),3,3),np.nan)
    pos={stamps[t]:j for j,t in enumerate(IX)}
    with gzip.open(root/GPU,"rt",encoding="utf-8",newline="") as f:
        g=csv.reader(f)
        check(next(g)=="time_utc obs_t obs_h1 obs_h2 obs_h3 model seed pred_h1 pred_h2 pred_h3".split(),"GPU header")
        for row in g:
            if row[5]!="gnn_dynamic_obs":
                continue
            i,s=pos[row[0]],SEEDS.index(int(row[6]))
            check(np.isnan(gpu[i,s]).all() and list(map(float,row[1:5]))==[dst[IX[i]],*y[i]],"GPU labels")
            gpu[i,s]=row[7:10]
    check(np.isfinite(gpu).all(),"incomplete archive")
    delta=np.empty((len(IX),2,3,3))
    info=np.empty((len(IX),4),int)
    paired=0
    from itertools import zip_longest
    for j,(r,g) in enumerate(zip_longest(records(folder/"abg_deltas.csv"),records(root/GRAPH))):
        check(r is not None and g is not None and r["t_start_utc"]==str(T[j])+":00Z"
              and g["time_start_utc"]==str(T[j])+"Z" and g["issue_end_utc"]==str(T[j]+np.timedelta64(1,"h"))+"Z","pair UTC")
        info[j]=[int(r[k]) for k in ("history60_xy","valid_dh12","nodes","abg_degree")]
        check(info[j,2]==int(g["n_valid"]),"node count")
        for k,kind in enumerate(("cpu_minus_gpu","drop_minus_cpu")):
            delta[j,k]=[[float(r[f"{kind}_{s}_h{h}"]) for h in (1,2,3)] for s in SEEDS]
        paired+=1
    check(paired==len(IX) and np.isfinite(delta).all(),"paired origins")
    hist,num,n,degree=info.T
    active=num>=10
    check(((num>=0)&(num<=12)&(degree>=0)&(degree<n)).all() and
          np.all(degree[~active]==0) and np.all(delta[~active,1]==0),"inactive control")
    # The QC archive ends 2023 with complete hours. A 60-hour envelope crosses
    # New Year for 59 starts, but a valid node requires 10 of 12 differences.
    check(np.array_equal(hist,IX<8760+59) and active[IX<8760].all(),"history")
    check(np.array_equal(num[IX>=8760],np.maximum(0,11-np.arange((IX>=8760).sum()))),"New Year dH support")
    cpu=gpu+delta[:,0]
    drop=cpu+delta[:,1]
    check(all(np.array_equal(z,z.astype(np.float32)) for z in (cpu,drop)), "CPU float32 reconstruction")
    check(np.array_equal(cpu[~active],drop[~active]),"inactive predictions")
    print("PASS QC fingerprint, UTC labels, targets, extension nodes, inactive controls:",int((~active).sum()))
    print("max |CPU-GPU| seed, ensemble nT",abs(delta[:,0]).max(),abs(delta[:,0].mean(1)).max())
    return dst,y,info,np.stack([gpu,cpu,drop])


def paired_rmse(e,select,w):
    # Per-week sums and denominators for the requested period only. Keep UTC
    # blocks intact across the year boundary, never shift selected hours.
    b=IX[select]//168
    count=np.bincount(b,minlength=105)
    sse=np.stack([np.bincount(b,weights=z*z,minlength=105) for z in e[select].T],axis=1)
    nums=np.einsum("ij,jh->ih",w,sse,optimize=False)
    den=np.einsum("ij,j->i",w,count,optimize=False)
    check((den>0).all(),"empty resample")
    rmse=np.sqrt(nums/den[:,None])
    return np.column_stack((rmse,rmse.mean(axis=1)))


def warnings50(dst,pred,root):
    above=dst>-50
    ok=np.convolve(above.astype(int),np.ones(24,int),mode="valid")==24
    events=np.flatnonzero(ok[:-1]&~above[24:])+24
    ready=above[IX]  # merge24 only requires t above the threshold.
    check(len(events)==50 and ok[IX-23].sum()==15070,"risk set")
    ref,=(r for r in records(root/FROZEN) if r["model"]=="gnn_dynamic_obs" and r["mode"]=="pre_upto_3h"
          and r["seed_basis"].startswith("ensemble") and float(r["threshold_nT"])==-50)
    leads=[]
    rows=[]
    for name,forecast in zip(("gpu","cpu","drop"),pred):
        trigger=IX[ready&(forecast.min(axis=1)<=-50)]
        check(np.array_equal(trigger,IX[ready&(forecast.astype("f4").min(axis=1)<=-50)]),"threshold rounding")
        groups=np.split(trigger,np.flatnonzero(np.diff(trigger)>24)+1) if len(trigger) else []
        matched={}
        for group in groups:
            hit=next(((int(e),int(e-t)) for t in group for e in events if 1<=e-t<=3 and e not in matched),None)
            if hit:
                matched[hit[0]]=hit[1]
        lead=np.array([matched.get(e,0) for e in events])
        leads.append(lead)
        n=len(matched)
        row=dict(model=name,threshold=-50,n_events=len(events),eligible=int(ready.sum()),raw=len(trigger),
                 alerts=len(groups),hits=n,misses=len(events)-n,false_alarms=len(groups)-n,
                 h1=int((lead==1).sum()),h2=int((lead==2).sum()),h3=int((lead==3).sum()),
                 early=int((lead>=2).sum()),different_lead_vs_gpu=int((lead!=leads[0]).sum()))
        if name=="gpu":
            archived=[r for r in records(root/"lead/lead_events.csv") if r["protocol"]=="merge24"
                      and float(r["threshold_nT"])==-50]
            check([(str(DAYS[e])+":00:00Z",h) for e,h in zip(events,lead)]==
                  [(r["event_start_utc"],int(r["gnn_dynamic_obs"] or 0)) for r in archived],"event pairs")
            check([row[k] for k in ("n_events","alerts","hits","misses","false_alarms","h1","h2","h3")]==
                  [int(ref[k]) for k in ("n_events","n_merged_alerts","hits","misses","false_alarms","lead_1h","lead_2h","lead_3h")],"frozen merge24")
        rows.append(row)
    return rows


def compute(root,folder):
    dst,y,info,pred=load(root,folder)
    ens=pred.mean(axis=2)
    hist,num,n,degree=info.T
    active=num>=10
    ids=np.random.default_rng(20261223).integers(0,105,(5000,105))
    weights=np.stack([np.bincount(row,minlength=105) for row in ids]).astype(float)
    scores,summary,boundary=[],[],[]
    for period,select in (("2023",IX<8760),("2024",IX>=8760),("all",IX>=0)):
        boot,masked=[paired_rmse(f-y,select,weights) for f in ens[1:]]
        # Re-expand four sampled calendar draws to verify variable denominators.
        groups=[np.flatnonzero(select & (IX//168==b)) for b in range(105)]
        for j,draw in enumerate(ids[:4]):
            positions=np.concatenate([groups[b] for b in draw])
            for f,scored in zip(ens[1:],(boot,masked)):
                direct=np.sqrt(np.mean((f[positions]-y[positions])**2,axis=0))
                np.testing.assert_allclose(scored[j,:3],direct,rtol=0,atol=1e-10)
        lo,hi=np.quantile(masked-boot,[.025,.975],axis=0)
        for k,label in enumerate((*SEEDS,"ensemble")):
            p=ens[:,select] if k==3 else pred[:,select,k]
            rms=np.sqrt(np.mean((p-y[select])**2,axis=1))
            diff=abs(p[2]-p[1])
            gap=abs(p[1]-p[0])
            for h in range(4):
                gpu,cpu,drop=rms[:,h] if h<3 else rms.mean(axis=1)
                shift,errors=(diff[:,h],gap[:,h]) if h<3 else (diff,gap)
                row=dict(period=period,seed=label,h=str(h+1) if h<3 else "mean3",n=int(select.sum()),
                         gpu_rmse=gpu,cpu_rmse=cpu,drop_rmse=drop,delta_rmse=drop-cpu,
                         ci025=lo[h] if k==3 else "NA",ci975=hi[h] if k==3 else "NA",
                         mean_abs_change=shift.mean(),max_abs_change=shift.max(),
                         mean_abs_cpu_gpu=errors.mean(),max_abs_cpu_gpu=errors.max())
                scores.append(row)
        summary.append(dict(period=period,n=int(select.sum()),history60_xy=int(hist[select].sum()),
                       abg_valid=int(active[select].sum()),abg_with_edge=int((degree[select]>0).sum()),
                       changed_origins=int((diff.max(axis=1)>0).sum()),gpu_R=gpu,cpu_R=cpu,drop_R=drop,
                       delta_R=drop-cpu,ci025=lo[3],ci975=hi[3],mean_abs_change=diff.mean(),
                       max_abs_change=diff.max(),max_abs_cpu_gpu=gap.max()))
    for j in np.flatnonzero((IX>=8760)&(IX<8760+60)):
        d=ens[2,j]-ens[1,j]
        boundary.append(dict(t_start_utc=str(T[j])+":00Z",issue_end_utc=str(T[j]+np.timedelta64(1,"h"))+":00Z",
                        history60_xy=hist[j],valid_dh12=num[j],abg_valid=int(active[j]),abg_degree=degree[j],
                        delta_h1=d[0],delta_h2=d[1],delta_h3=d[2]))
    return {"summary":summary,"rmse":scores,"boundary":boundary,"alerts":warnings50(dst,ens,root)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=HERE.parent)
    ap.add_argument("--tables",type=Path,default=HERE)
    ap.add_argument("--write",action="store_true",help="create new CSVs only")
    a=ap.parse_args()
    for key,rows in compute(a.root.resolve(),a.tables.resolve()).items():
        path=a.tables/("abg_"+key+".csv")
        if a.write:
            with path.open("x",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        saved=list(records(path))
        check(len(rows)==len(saved),key+" row count")
        for r,s in zip(rows,saved):
            check(r.keys()==s.keys() and all(str(v)==s[k] if isinstance(v,str) else
                  abs(float(v)-float(s[k]))<=1e-10 for k,v in r.items()),key+" verification")
        print("PASS",path.name,len(rows),"rows")
        if key=="summary":
            for r in rows:
                print(r["period"],"drop - CPU, nT %.9f [%.9f, %.9f]"%(r["delta_R"],r["ci025"],r["ci975"]))


if __name__=="__main__":
    main()
