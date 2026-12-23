"""Run held-out inference only after the validation checkpoint manifest is present."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from prep import (BLIND,arrange,globals_raw,CFG,DATA,OUT,CKPT,DATASHA,PLANSHA,SCALE,T,END,GLOBAL,build,read,sha,write_json,
                  path_for,indices,segment,guard_features)
from src.dataset import (build_batch_adjacency,build_tabular_index_sw_features,
                         compute_dynamic_corr_adj_batch,permute_adj_only)
from src.train import (ALL_MODEL_NAMES,GNN_MODES,configure_resources,get_device,
                       VectorizedBatchProvider,predict_neural,build_neural_model)
from src.models import LinearRidgeIndexSW
from protocol import (evaluate_alerts,BLIND as ALERT_BLIND,THRESHOLD,ready_from_past,GRID,MODELS,SEEDS,PERIODS,crossed,classify,split_mask,as_runs,centered_moments)

H=np.arange(1,4)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def verify_lock(target):
    config=load_json(OUT/f"{target}_config.json")
    lock=load_json(OUT/f"{target}_frozen.json")
    assert config["target"]==target and config["input_sha256"]==DATASHA
    assert config["plan_sha256"]==sha("latency-plan.md")==PLANSHA
    assert config["config"]==json.loads(json.dumps(CFG.to_dict()))
    assert config["scale_nT"]>0 and set(config["fields"])&{"dst","ae","au","al"}=={target}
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
            a,mask=build_batch_adjacency(m[4:],hw,provider.static_geo,ii,CFG,42)
            assert torch.equal(mask,expected) and torch.isfinite(a).all() and (a>=0).all()
            assert not (a*(1-mask[:,:,None]*mask[:,None,:])).any()
            if m=="gnn_dynamic_obs":
                edge_counts.extend(torch.triu(a,diagonal=1).gt(0).sum((1,2)).cpu().tolist())
        for s in SEEDS[1:]:
            a,mask=build_batch_adjacency("dynamic_perm",hw,provider.static_geo,ii,CFG,s)
            assert torch.equal(mask,expected) and torch.isfinite(a).all()
    c=np.array(counts,dtype=np.uint8)
    e=np.array(edge_counts,dtype=np.uint16)
    return dict(mask_sha256=digest.hexdigest(),no_node=int((c==0).sum()),no_edge=int((e==0).sum()),
                node_min=int(c.min()),node_median=float(np.median(c)),node_max=int(c.max()),
                edge_median=float(np.median(e)),n_windows=len(c)),c,e


def check_pairwise(raw,data,idx):
    ix=idx[np.linspace(0,len(idx)-1,12,dtype=int)]
    field=raw["B"][ix[:,None]+np.arange(-12,1)].astype(float)
    nw=np.diff(np.sqrt(field[:,:,:,0]**2+field[:,:,:,1]**2),axis=1).astype("f4")
    np.testing.assert_array_equal(nw,data.dh_series[ix[:,None]+np.arange(-11,1)])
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


def altered_data(raw,data,norm,scale,ix):
    # Check every legal origin. One perturbation per 64-hour group cannot
    # overlap another member's 24-hour history or any input to this Dst channel.
    assert ALERT_BLIND==BLIND
    x=raw["dst"]
    assert np.isfinite(x).all()
    ready=np.stack([ready_from_past(x,ix,t) for t in THRESHOLD])
    alt_elig=np.zeros_like(ready)
    alt_labels=x.astype(float)+10003.
    if BLIND:
        test=arrange(dict(raw,dst=alt_labels),T)
        alt=build(test,norm,scale,{"test":(0,len(GRID))},origin=data.origin)
        for j,t in enumerate(THRESHOLD):
            alt_elig[j]=ready_from_past(alt_labels,ix,t)
        assert not data.index.any() and not data.global_features[:,[0,1,9]].any()
    else:
        np.testing.assert_array_equal(data.index[ix],x[ix-1])
        np.testing.assert_array_equal(data.index[ix[:,None]+np.arange(-11,1)],x[ix[:,None]+np.arange(-12,0)])
        checked=np.zeros(len(ix),bool)
        for k in range(64):
            jj=ix[k::64]
            y=x.copy()
            changed=jj[:,None]+np.arange(4)
            y[changed]+=10003.
            test=arrange(dict(raw,dst=y),T)
            np.testing.assert_array_equal(indices(test["index"],0,len(x)),ix)
            win=jj[:,None]+np.arange(-11,1)
            np.testing.assert_array_equal(test["index"][win],data.index[win])
            np.testing.assert_array_equal(test["index"][jj],data.index[jj])
            np.testing.assert_array_equal(np.isfinite(test["index"][win]).astype("f4"),data.global_features[win,9])
            for i,channel in enumerate(globals_raw(test)[:2]):
                mu,sd=norm["global"][i]
                z=np.clip((channel[win]-mu)/sd,-25.,25.).astype("f4")
                np.testing.assert_array_equal(z,data.global_features[win,i])
            for j,t in enumerate(THRESHOLD):
                alt_elig[j,k::64]=ready_from_past(y,jj,t)
            checked[k::64]=True
        assert checked.all()
        # The above checks prove that the original tensors implement all
        # counterfactual input windows. The same replacement changes all labels.
        alt=SimpleNamespace(**vars(data))
        alt.labels=alt_labels.astype("f4")
    for key in ["index","node_features","global_features","static_geo_adj","dh_series"]:
        np.testing.assert_array_equal(getattr(alt,key),getattr(data,key))
    assert np.all(alt.labels!=data.labels)
    assert alt.origin==data.origin
    np.testing.assert_array_equal(alt.split_indices["test"],ix)
    np.testing.assert_array_equal(alt_elig,ready)
    # Direct single-origin perturbations also change all later Dst within the local block.
    for t in ix[[0,1234,12000,-1]]:
        guard_features(raw,norm,data,t)
        block={name:v.copy() for name,v in segment(raw,t-59,t+4).items()}
        block["dst"][59:]+=10003.
        arrange(block,0)
        probe=build(block,norm,scale,{"test":(0,63)},origin=T+t-59)
        for name in ["index","global_features","node_features","dh_series"]:
            np.testing.assert_array_equal(getattr(probe,name)[48:60],getattr(data,name)[t-11:t+1])
    return alt,ready,alt_elig


def controls(data,w,scale,center):
    x,d,_=build_tabular_index_sw_features(data,data.split_indices["test"],12)
    reg=LinearRidgeIndexSW._predict_with_w(x,d,w)
    return np.stack([np.repeat(d[:,None],3,axis=1),reg]).astype(float)*scale+center


def infer(target,device,path):
    start=time.perf_counter()
    manifest=verify_lock(target)
    raw=read(target,T,END,path)
    scale=manifest["scale_nT"]
    center=manifest["stats"]["center"]
    assert raw["codes"].tolist()==manifest["codes"]
    np.testing.assert_array_equal(raw["time"],GRID)
    data=build(raw,manifest["stats"],scale,{"test":(0,len(GRID))},origin=T)
    x=raw["dst"]
    ix=data.split_indices["test"]
    assert np.isnan(data.dh_series[0]).all()
    np.testing.assert_array_equal(ix,np.arange(59,len(GRID)-3))
    assert len(ix)==17482 and np.isfinite(x).all()
    y=x[ix[:,None]+H]
    np.testing.assert_array_equal(np.rint(data.labels.astype(float)*scale+center),x)
    provider=VectorizedBatchProvider(data,CFG,device)
    audit,nodes,edges=graph_audit(provider)
    audit["pairwise_checked"]=check_pairwise(raw,data,ix)
    audit.update(target=target,first_input=str(GRID[0]),first_t=str(GRID[ix[0]]),last_t=str(GRID[ix[-1]]),
                 last_label=str(GRID[ix[-1]+3]),issue_index_sha256=hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest())
    alt,ready,alt_elig=altered_data(raw,data,manifest["stats"],scale,ix)
    alternate=VectorizedBatchProvider(alt,CFG,device)
    audit2,nodes2,edges2=graph_audit(alternate)
    np.testing.assert_array_equal(nodes,nodes2)
    np.testing.assert_array_equal(edges,edges2)
    assert audit["mask_sha256"]==audit2["mask_sha256"]
    with np.load(path_for(target,"ridge_index_sw",0),allow_pickle=False) as z:
        w=z["W"]
    ctrl=controls(data,w,scale,center)
    alt_ctrl=controls(alt,w,scale,center)
    np.testing.assert_array_equal(ctrl,alt_ctrl)
    pred=np.empty((len(MODELS),3,len(ix),3),dtype="f8")
    pred[:2]=ctrl[:,None]
    alternative=np.empty_like(pred)
    alternative[:2]=alt_ctrl[:,None]
    empty={name:v.copy() for name,v in segment(raw,0,63).items()}
    empty["B"][:60]=np.nan
    blank=VectorizedBatchProvider(build(empty,manifest["stats"],scale,{"test":(0,63)},origin=T),CFG,device)
    print(target,"GUARD",json.dumps(audit),flush=True)
    del raw
    gc.collect()
    tests=0
    for i,m in enumerate(MODELS[2:],2):
        for k,s in enumerate(SEEDS):
            net=network(target,m,s,device)
            forecast,actual=predict_neural(net,m,provider,"test",CFG,s)
            cf,changed=predict_neural(net,m,alternate,"test",CFG,s)
            np.testing.assert_array_equal(forecast,cf)
            assert (actual!=changed).all()
            np.testing.assert_array_equal(np.rint(actual.astype(float)*scale+center),y)
            np.testing.assert_array_equal(provider.splits["test"].cpu().numpy(),ix)
            pred[i,k]=forecast.astype(float)*scale+center
            assert np.isfinite(pred[i,k]).all()
            alternative[i,k]=cf.astype(float)*scale+center
            p_empty,_=predict_neural(net,m,blank,"test",CFG,s)
            assert np.isfinite(p_empty).all()
            tests+=len(ix)
            del net
            print(target,m,s,"finite, aligned, counterfactual invariant",round(time.perf_counter()-start,3),flush=True)
    audit.update(counterfactual_forecasts=tests,empty_counterfactual_singles=18,changed_predictions=0,
                 matched_targets=True,all_finite=True,issue_mask_without_future_labels_verified=True,
                 alert_inputs_invariant=True,history_disabled=BLIND,dst_delay_hours=None if BLIND else 1)
    with np.load(path,allow_pickle=False) as z:
        prev=z["dst"][T-24:T]
    calendar={}
    for no,thr in enumerate(THRESHOLD):
        events,eligible,left=classify(thr,x,prev,ix)
        np.testing.assert_array_equal(eligible,ready[no])
        calendar["events"+str(no)]=events
        calendar["left"+str(no)]=left
    moments=np.empty((8,4,3,6,3),float)
    signals=np.empty((2,8,4,len(ix),3),bool)
    errors=np.empty((8,4,len(ix),3),float)
    for i,k,m,s,forecast in as_runs(pred):
        errors[i,k]=np.abs(forecast-y)
        for no,thr in enumerate(THRESHOLD):
            signals[no,i,k]=crossed(thr,forecast)
        for j,period in enumerate(PERIODS):
            sel=split_mask(ix,period)
            moments[i,k,j]=centered_moments(y[sel],forecast[sel])
    assert np.isfinite(moments[1:]).all() and np.isfinite(errors).all()
    checked_alerts=0
    for i,k,m,s,forecast in as_runs(alternative):
        for no,thr in enumerate(THRESHOLD):
            empty_events=np.array([],dtype=int)
            new_signal=crossed(thr,forecast)
            np.testing.assert_array_equal(new_signal,signals[no,i,k])
            original=evaluate_alerts(thr,ix,ready[no],signals[no,i,k],empty_events,m,s)
            altered=evaluate_alerts(thr,ix,alt_elig[no],new_signal,empty_events,m,s)
            assert original==altered
            checked_alerts+=1
    audit["counterfactual_alert_ledgers"]=checked_alerts
    dest=OUT/f"{target}_evidence.npz"
    np.savez_compressed(dest,errors=errors,moments=moments,t_start=GRID[ix],indices=ix,ready=ready,
                        signals=signals,nodes=nodes,edges=edges,models=np.array(MODELS),seeds=np.array(SEEDS),**calendar)
    audit.update(sha256=sha(dest),elapsed_s=time.perf_counter()-start)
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
