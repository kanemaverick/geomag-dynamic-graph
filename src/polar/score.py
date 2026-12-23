"""One-command NumPy-only audit and table reconstruction, using no raw observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from protocol import (THRESHOLD,SEEDS,GRID,YEARS,PERIODS,MODELS,PAIRS,N_BOOT,BOOT_SEED,split_mask,
                      as_runs,evaluate_alerts,events_table,stamps)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def write_csv(path,rows,verify):
    if not rows:
        raise ValueError(path)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    if verify:
        with path.open(encoding="utf-8",newline="") as f:
            old=list(csv.DictReader(f))
        assert len(old)==len(rows),path
        assert list(old[0])==fields,path
        for i,(a,b) in enumerate(zip(old,rows)):
            for field in fields:
                if a[field]==str(b.get(field,"")):
                    continue
                if isinstance(b.get(field), (np.floating,float)):
                    assert np.isclose(float(a[field]),b[field],atol=1e-9,rtol=1e-9),(path,i,a,b)
                else:
                    raise AssertionError((path,i,field,a,b))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def config_and_training(root,target):
    data=lambda name:json.loads((root/f"{target}_{name}.json").read_text(encoding="utf-8"))
    cfg=data("config")
    frozen=data("frozen")
    audit=data("audit")
    assert len(frozen)==19 and cfg["target"]==target and cfg["model_order"]==list(MODELS)
    assert set(cfg["fields"])&{"ae","dst","au","al"}=={target}
    assert cfg["config"]["test_seeds"]==list(SEEDS)
    assert cfg["plan_sha256"]==sha("polar-plan.md")
    for file,digest in cfg["source_sha256"].items():
        assert sha(file)==digest,file
    assert audit["sha256"]==sha(root/f"{target}_evidence.npz")
    assert audit["changed_predictions"]==0 and audit["all_finite"] and audit["matched_targets"]
    assert audit["counterfactual_singles"]==audit["empty_counterfactual_singles"]==72
    assert audit["pairwise_checked"]==12*68*67//2 and audit["issue_mask_without_future_labels_verified"]
    logs=[json.loads(r) for r in (root/f"{target}_elapsed.jsonl").read_text().splitlines()]
    assert logs[0]["event"]=="BEGIN" and logs[-1]["event"]=="FROZEN"
    assert all(a["elapsed_s"]<=b["elapsed_s"] for a,b in zip(logs,logs[1:]))
    def rows(event,model=None,seed=None):
        return [r for r in logs if r["event"]==event and (model is None or r["model"]==model)
                and (seed is None or r["seed"]==seed)]
    guard,=rows("SPLIT")
    assert guard["train_last_target"]<guard["val_first_input"] and guard["val_last_target"]==78887
    assert guard["perturbed_windows"]==5 and len(rows("GRAPH_GUARD"))==1
    assert len(rows("COMPLETE"))==len(rows("START"))==18
    train=[]
    for m in MODELS:
        for s in (SEEDS if m in MODELS[2:] else [0]):
            if s:
                start,=rows("START",m,s)
                done,=rows("COMPLETE",m,s)
                epochs=rows("EPOCH",m,s)
                assert [r["epoch"] for r in epochs]==list(range(1,len(epochs)+1))
                best=float("inf")
                for r in epochs:
                    assert np.isclose(np.mean(r["val_rmse_h"]),r["val_rmse_mean3"],atol=1e-12)
                    assert r["improved"]==(r["val_rmse_mean3"]<best-1.e-5)
                    if r["improved"]:
                        best=r["val_rmse_mean3"]
                        chosen=r["epoch"]
                    assert r["epoch"]-chosen<=9
                assert done["best_epoch"]==chosen and abs(done["val_rmse_mean3"]-best)<1e-5
                assert len(epochs)==min(chosen+9,30)
                digest=frozen[f"{target}_{m}_{s}.npz"]
                assert done["sha256"]==digest
                if m.startswith("gnn_"):
                    init,=rows("INIT_GUARD",seed=s)
                    assert start["init_sha256"]==init["init_sha256"]
                    assert done["num_params"]==start["num_params"]==91387
            else:
                done,=rows("BASELINE",m)
                epochs=[]
                if m=="ridge_index_sw":
                    assert done["sha256"]==frozen[f"{target}_{m}_0.npz"]
            train.append(dict(target=target,model=m,seed=s or "fixed",params=done["num_params"],
                         epochs=len(epochs),best_epoch=done.get("best_epoch","NA"),train_seconds=done.get("train_seconds","NA"),
                         val_rmse_mean3=done["val_rmse_mean3"],**{f"val_rmse_{h+1}h":x for h,x in enumerate(done["val_rmse_h"])},
                         init_sha256=start["init_sha256"] if s else "",weight_sha256=done["sha256"] or ""))
    print(target,"epoch lines",len(rows("EPOCH")),"seconds through freeze",round(logs[-1]["elapsed_s"],2))
    return audit,train


def draws():
    # Original 26,304 hours, including isolation margins. No compacting after filtering.
    nblocks=(len(GRID)+167)//168
    rng=np.random.default_rng(BOOT_SEED)
    ids=rng.integers(0,nblocks,size=(N_BOOT,nblocks))
    weights=np.stack([np.bincount(i,minlength=nblocks) for i in ids]).astype("f8")
    assert np.all(weights.sum(1)==nblocks)
    print("shared draws sha256",hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest())
    return weights


def bootstrap(errors,ix,weights):
    # errors: time x model x seed-or-ensemble x lead
    block=ix//168
    n=weights.shape[1]
    counts=np.bincount(block,minlength=n)
    sums=np.zeros((n,)+errors.shape[1:],float)
    np.add.at(sums,block,errors**2)
    den=weights@counts
    assert (den>0).all()
    resampled=(weights@sums.reshape(n,-1))/den[:,None]
    horizon=np.sqrt(resampled.reshape((len(weights),)+errors.shape[1:]))
    return np.concatenate([horizon,horizon.mean(-1,keepdims=True)],axis=-1),counts


def score(root,target,z,weights,tables):
    a,history=config_and_training(root,target)
    tables["training"].extend(history)
    assert set(z.files)==set("errors moments t_start indices ready events left signals nodes edges models seeds".split())
    ix=z["indices"]
    np.testing.assert_array_equal(ix,np.arange(59,len(GRID)-3))
    assert a["issue_index_sha256"]==hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest()
    np.testing.assert_array_equal(z["t_start"],GRID[ix])
    np.testing.assert_array_equal(z["seeds"],SEEDS)
    np.testing.assert_array_equal(z["models"],MODELS)
    err=z["errors"]
    moments=z["moments"]
    events=z["events"]
    ready=z["ready"]
    signals=z["signals"]
    nodes,edges=z["nodes"],z["edges"]
    assert err.shape==(8,3,len(ix),3) and np.isfinite(err).all()
    assert moments.shape==(8,4,4,5,3) and np.isfinite(moments).all()
    assert signals.shape==(8,4,len(ix),3) and ready.shape==ix.shape
    assert (np.diff(events)>24).all() and len(events)==a["events"]
    assert np.all(err[:2]==err[:2,:1]) and int(ready.sum())==a["eligible_hours"]
    assert (edges<=nodes.astype(int)*(nodes.astype(int)-1)//2).all()
    assert (not signals[0,:,ready].any()) and np.all(signals[:2,:3]==signals[:2,:1])
    tables["events"].extend(events_table(target,ix,ready,events,z["left"]))
    labels=[*map(str,SEEDS),"ensemble"]
    for i,k,m,s,e in as_runs(err):
        summary,ledger=evaluate_alerts(target,ix,ready,signals[i,k],events,m,s)
        tables["alerts"].append(summary)
        tables["alert_ledger"].extend(ledger)
    full=np.concatenate([err,err.mean(1,keepdims=True)],axis=1).transpose(2,0,1,3)
    for j,period in enumerate(PERIODS):
        sel=split_mask(ix,period)
        n=int(sel.sum())
        errors=full[sel]
        rmse=np.sqrt((errors**2).mean(0))
        mae=np.abs(errors).mean(0)
        yy,ye,r_direct,rmse_direct,mae_direct=np.moveaxis(moments[:,:,j],2,0)
        ee=((errors-errors.mean(0))**2).sum(0)
        r=(yy+ye)/np.sqrt(yy*(yy+2*ye+ee))
        for v,b in ((rmse,rmse_direct),(mae,mae_direct),(r,r_direct)):
            np.testing.assert_allclose(v,b,rtol=1e-10,atol=1e-10)
        curves,blockcount=bootstrap(errors,ix[sel],weights)
        periodscores=np.concatenate([rmse,rmse.mean(-1,keepdims=True)],axis=-1)
        if period=="all":
            for block,v in enumerate(blockcount):
                end=min(len(GRID)-1,(block+1)*168-1)
                tables["blocks"].append(dict(target=target,block=block,start_utc=stamps(block*168),
                    end_exclusive_utc=stamps(end,1),calendar_hours=end-block*168+1,n=int(v)))
        tables["coverage"].append(dict(target=target,period=period,n=n,first_t=stamps(ix[sel][0]),
            last_t=stamps(ix[sel][-1]),first_issue_end=stamps(ix[sel][0],1),last_verification_end=stamps(ix[sel][-1],4),
            nodes_min=int(nodes[sel].min()),nodes_median=np.median(nodes[sel]),nodes_max=int(nodes[sel].max()),
            empty_nodes=int((nodes[sel]==0).sum()),edges_median=np.median(edges[sel]),empty_edges=int((edges[sel]==0).sum())))
        for i,m in enumerate(MODELS):
            for k,s in enumerate(labels):
                base=dict(target=target,period=period,model=m,seed=s,n=n)
                tables["mean3"].append(dict(**base,rmse_mean3=periodscores[i,k,-1],
                    rmse_1h=rmse[i,k,0],rmse_2h=rmse[i,k,1],rmse_3h=rmse[i,k,2],
                    skill_vs_persistence=1-periodscores[i,k,-1]/periodscores[0,k,-1]))
                for h in range(3):
                    tables["metrics"].append(dict(**base,h=h+1,rmse=rmse[i,k,h],
                        mae=mae[i,k,h],r=r[i,k,h],skill_vs_persistence=1-rmse[i,k,h]/rmse[0,k,h]))
        for left,right in PAIRS:
            li,ri=MODELS.index(left),MODELS.index(right)
            delta=periodscores[li]-periodscores[ri]
            lo,hi=np.percentile(curves[:,li]-curves[:,ri],[2.5,97.5],axis=0)
            for k,s in enumerate(labels):
                for h,label in enumerate((1,2,3,"mean3")):
                    tables["paired_ci"].append(dict(target=target,period=period,left=left,right=right,
                        seed=s,h=label,n=n,delta_rmse=delta[k,h],ci025=lo[k,h],ci975=hi[k,h],
                        blocks_total=weights.shape[1],blocks_with_data=int((blockcount>0).sum()),
                        draws=N_BOOT,rng_seed=BOOT_SEED))
        if period=="all":
            print(target,n,"ensemble dynamic RMSE",periodscores[7,3].tolist())
    return a


def run(root,dest,verify):
    weights=draws()
    tables={key:[] for key in "training events alerts alert_ledger coverage blocks mean3 metrics paired_ci".split()}
    audits=[]
    for target in THRESHOLD:
        with np.load(root/f"{target}_evidence.npz",allow_pickle=False) as z:
            audits.append(score(root,target,z,weights,tables))
    for key in ("mask_sha256","issue_index_sha256"):
        assert audits[0][key]==audits[1][key]
    for name,rows in tables.items():
        write_csv(dest/f"{name}.csv",rows,verify)
    print("OK", {key:len(rows) for key,rows in tables.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,default=Path("outputs"))
    ap.add_argument("--out",type=Path,default=Path("tables"))
    ap.add_argument("--verify",action="store_true",help="compare all tables read-only")
    args=ap.parse_args()
    run(args.input,args.out,args.verify)
