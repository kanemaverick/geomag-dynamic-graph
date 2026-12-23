"""Run held-out inference only after both training manifests are present."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from prep import (CFG,DATA,OUT,CKPT,DATASHA,PLANSHA,SCALE,T,END,GLOBAL,build,read,sha,write_json,
                  path_for,indices,segment,guard_features)
from src.dataset import (build_batch_adjacency,build_tabular_index_sw_features,
                         compute_dynamic_corr_adj_batch,permute_adj_only)
from src.train import (ALL_MODEL_NAMES,GNN_MODES,configure_resources,get_device,
                       VectorizedBatchProvider,predict_neural,build_neural_model)
from src.models import LinearRidgeIndexSW
from protocol import (GRID,MODELS,SEEDS,PERIODS,crossed,classify,split_mask,as_runs,centered_moments)

H=np.arange(1,4)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def verify_lock(target):
    config=load_json(OUT/f"{target}_config.json")
    lock=load_json(OUT/f"{target}_frozen.json")
    assert config["target"]==target and config["input_sha256"]==DATASHA
    assert config["plan_sha256"]==sha("polar-plan.md")==PLANSHA
    assert config["config"]==json.loads(json.dumps(CFG.to_dict()))
    assert config["scale_nT"]==SCALE[target] and set(config["fields"])&{"dst","ae","au","al"}=={target}
    assert tuple(config["model_order"])==MODELS==ALL_MODEL_NAMES and CFG.test_seeds==SEEDS
    assert len(lock)==19
    for name,digest in config["source_sha256"].items():
        assert sha(name)==digest
    for name,digest in lock.items():
        assert sha(CKPT/name)==digest
    return config


def network(target,model,seed,device):
    net=build_neural_model(model,12,14,CFG)
    with np.load(path_for(target,model,seed),allow_pickle=False) as z:
        assert all(np.isfinite(z[k]).all() for k in z.files)
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files},strict=True)
    return net.to(device).eval()


def controls(data,where,scale,w):
    copy=SimpleNamespace(index=np.rint(data.index*scale),global_features=data.global_features)
    x,d,y=build_tabular_index_sw_features(copy,data.split_indices[where],12)
    return np.repeat(d[:,None],3,axis=1),LinearRidgeIndexSW._predict_with_w(x,d,w),y


@torch.no_grad()
def graph_audit(provider):
    counts=[]
    edge_counts=[]
    digest=hashlib.sha256()
    # Check eligibility after the full model-specific adjacency operation for every test issue.
    for batch in provider.iter_batches("test",256):
        hw,ii=batch["h_win"],batch["t_idx"]
        expected=(torch.isfinite(hw).sum(1)>=10).float()
        counts.extend(expected.sum(1).int().cpu().tolist())
        digest.update(expected.cpu().numpy().astype("u1").tobytes())
        for m in GNN_MODES:
            a,mask=build_batch_adjacency(m[4:],hw,provider.static_qd,ii,CFG,42)
            assert torch.equal(mask,expected) and torch.isfinite(a).all() and (a>=0).all()
            assert not (a*(1-mask[:,:,None]*mask[:,None,:])).any()
            if m=="gnn_dynamic_obs":
                edge_counts.extend(torch.triu(a,diagonal=1).gt(0).sum((1,2)).cpu().tolist())
        for s in SEEDS[1:]:
            a,mask=build_batch_adjacency("dynamic_perm",hw,provider.static_qd,ii,CFG,s)
            assert torch.equal(mask,expected) and torch.isfinite(a).all()
    c=np.array(counts,dtype=np.uint8)
    e=np.array(edge_counts,dtype=np.uint16)
    return dict(mask_sha256=digest.hexdigest(),no_node=int((c==0).sum()),no_edge=int((e==0).sum()),
                node_min=int(c.min()),node_median=float(np.median(c)),node_max=int(c.max()),
                edge_median=float(np.median(e)),n_windows=len(c)),c,e


def check_pairwise(raw,data,idx):
    ix=idx[np.linspace(0,len(idx)-1,12,dtype=int)]
    nw=np.diff(raw["B"][ix[:,None]+np.arange(-12,1),:,0],axis=1).astype("f4")
    np.testing.assert_array_equal(nw,data.dn_series[ix[:,None]+np.arange(-11,1)])
    obs,mask=compute_dynamic_corr_adj_batch(torch.from_numpy(nw))
    checked=0
    for k,window in enumerate(nw):
        for i in range(68):
            for j in range(i):
                row=window[:,[i,j]].astype(float)
                pair=row[np.isfinite(row).all(1)]
                expected=0.
                if len(pair)>=10:
                    a=pair-pair.mean(0)
                    denom=np.sqrt(np.prod((a*a).sum(0)))
                    if denom>1e-6:
                        corr=np.float32(np.dot(a[:,0],a[:,1])/denom)
                        expected=corr if corr>=np.float32(.7) else 0.
                assert abs(obs[k,i,j].item()-expected)<1e-6
                checked+=1
    for seed in SEEDS:
        pp=permute_adj_only(obs,mask,torch.tensor(ix+T),seed)
        assert not torch.equal(pp,obs)
        assert torch.equal(pp.flatten(1).sort(1).values,obs.flatten(1).sort(1).values)
    return checked


def counterfactuals(raw,data,norm,scale,w,device):
    result=[]
    for t in data.split_indices["test"][[0,1234,12000,-1]]:
        guard_features(raw,norm,data,t)
        orig=segment(raw,t-59,t+4)
        altered={k:v.copy() for k,v in orig.items()}
        for key in ["B","mlt",*GLOBAL]:
            altered[key][60:]=np.nan_to_num(altered[key][60:])+10003.
        empty={k:v.copy() for k,v in orig.items()}
        empty["B"][:60]=np.nan
        empty["mlt"][:60]=np.nan
        probes=[build(x,norm,scale,{"test":(0,63)},origin=T+t-59) for x in (orig,altered,empty)]
        before,after=[controls(p,"test",scale,w) for p in probes[:2]]
        assert all(np.array_equal(a,b) for a,b in zip(before[:2],after[:2]))
        assert not np.array_equal(before[2],after[2])
        result.append([VectorizedBatchProvider(p,CFG,device) for p in probes])
    return result


def infer(target,device,path):
    start=time.perf_counter()
    manifest=verify_lock(target)
    raw=read(target,T,END,path)
    scale=SCALE[target]
    assert raw["codes"].tolist()==manifest["codes"]
    np.testing.assert_array_equal(raw["time"],GRID)
    data=build(raw,manifest["stats"],scale,{"test":(0,len(GRID))},origin=T)
    x=raw["index"]
    ix=data.split_indices["test"]
    assert np.isnan(data.dn_series[0]).all() and ix[0]-59==0 and ix[-1]+3==len(GRID)-1
    # On this pinned file all current and future indices are complete. No future condition for warnings.
    np.testing.assert_array_equal(ix,indices(x,0,len(x),labels=False))
    assert len(ix)==26242 and np.isfinite(x).all()
    y=x[ix[:,None]+H]
    np.testing.assert_array_equal(np.rint(data.index*scale),x)
    provider=VectorizedBatchProvider(data,CFG,device)
    audit,nodes,edges=graph_audit(provider)
    audit["pairwise_checked"]=check_pairwise(raw,data,ix)
    audit.update(target=target,first_input=str(GRID[0]),first_t=str(GRID[ix[0]]),last_t=str(GRID[ix[-1]]),
                 last_label=str(GRID[ix[-1]+3]),issue_index_sha256=hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest())
    with np.load(path_for(target,"ridge_index_sw",0),allow_pickle=False) as z:
        w=z["W"]
    persistence,ridge,ycheck=controls(data,"test",scale,w)
    np.testing.assert_array_equal(y,ycheck)
    probes=counterfactuals(raw,data,manifest["stats"],scale,w,device)
    pred=np.empty((len(MODELS),3,len(ix),3),dtype="f8")
    pred[0]=persistence
    pred[1]=ridge
    print(target,"GUARD",json.dumps(audit),flush=True)
    del raw
    gc.collect()
    tests=0
    for i,m in enumerate(MODELS[2:],2):
        for k,s in enumerate(SEEDS):
            net=network(target,m,s,device)
            forecast,actual=predict_neural(net,m,provider,"test",CFG,s)
            np.testing.assert_array_equal(np.rint(actual*scale),y)
            np.testing.assert_array_equal(provider.splits["test"].cpu().numpy(),ix)
            pred[i,k]=forecast.astype(float)*scale
            assert np.isfinite(pred[i,k]).all()
            for triple in probes:
                a,b,c=[predict_neural(net,m,p,"test",CFG,s)[0] for p in triple]
                np.testing.assert_array_equal(a,b)
                assert np.isfinite(c).all()
                tests+=1
            del net
            print(target,m,s,"finite, aligned and future invariant",round(time.perf_counter()-start,3),flush=True)
    audit.update(counterfactual_singles=tests,empty_counterfactual_singles=tests,changed_predictions=0,
                 matched_targets=True,all_finite=True,issue_mask_without_future_labels_verified=True)
    with np.load(path,allow_pickle=False) as z:
        prev=z[target][T-24:T]
    events,ready,left=classify(target,x,prev,ix)
    moments=np.empty((8,4,4,5,3),float)
    signals=np.empty((8,4,len(ix),3),bool)
    for i,k,m,s,forecast in as_runs(pred):
        signals[i,k]=crossed(target,forecast)
        for j,period in enumerate(PERIODS):
            sel=split_mask(ix,period)
            moments[i,k,j]=centered_moments(y[sel],forecast[sel])
    err=pred-y
    assert np.isfinite(moments).all() and np.isfinite(err).all()
    # Export only prediction errors and aggregate moments, never targets or station records.
    dest=OUT/f"{target}_evidence.npz"
    np.savez_compressed(dest,errors=err,moments=moments,t_start=GRID[ix],indices=ix,ready=ready,
                        events=events,left=left,signals=signals,nodes=nodes,edges=edges,
                        models=np.array(MODELS),seeds=np.array(SEEDS))
    audit.update(sha256=sha(dest),elapsed_s=time.perf_counter()-start,events=len(events),eligible_hours=int(ready.sum()))
    write_json(OUT/f"{target}_audit.json",audit)
    print(target,"HELD_OUT_FINISHED",json.dumps(audit),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=DATA)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=ap.parse_args()
    configure_resources(2)
    for target in SCALE:
        verify_lock(target)
    for target in SCALE:
        infer(target,get_device(args.device),args.data)
        gc.collect()
