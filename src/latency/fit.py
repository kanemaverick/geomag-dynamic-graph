"""Freeze every 2022 validation checkpoint before any 2023-2024 evaluation."""
import argparse
import datetime
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prep import (CFG,SEEDS,DATA,OUT,CKPT,PLANSHA,DATASHA,SCALE,V,T,GLOBAL,
                  BLIND,build,read,sha,write_json,path_for,segment,fit_stats,guard_features)
from src.train import (ALL_MODEL_NAMES,GNN_MODES,configure_resources,get_device,VectorizedBatchProvider,
                       build_neural_model,train_single_model,set_all_seeds,compute_horizon_rmse)
from src.models import LinearRidgeIndexSW
from src.dataset import build_tabular_index_sw_features,build_batch_adjacency


def graph_guard(data,device):
    # Compare graph masks on real samples and one intentionally all-missing graph.
    ix=data.split_indices["train"][::1000]
    arr=data.dh_series[ix[:,None]+np.arange(-11,1)].copy()
    arr[-1]=np.nan
    hw=torch.as_tensor(arr,device=device)
    expected=(torch.isfinite(hw).sum(1)>=10).float()
    static=torch.as_tensor(data.static_geo_adj,device=device)
    obs=None
    for mode in ("identity","static_geo","dynamic_obs","dynamic_perm"):
        a,mask=build_batch_adjacency(mode,hw,static,torch.as_tensor(ix,device=device),CFG)
        assert torch.equal(mask,expected) and (a>=0).all() and torch.isfinite(a).all()
        assert torch.allclose(a,a.transpose(1,2)) and not a[-1].any()
        assert not (a*(1-mask[:,:,None]*mask[:,None,:])).any()
        if mode=="dynamic_obs":
            obs=a
        if mode=="dynamic_perm":
            assert not torch.allclose(a,obs)
            torch.testing.assert_close(a.flatten(1).sort(1).values,obs.flatten(1).sort(1).values,rtol=1e-5,atol=1e-6)
    return len(ix)-1


def fit(target,device,path):
    start=time.perf_counter()
    CKPT.mkdir(parents=True,exist_ok=True)
    logfile=OUT/f"{target}_elapsed.jsonl"
    def record(kind,**params):
        entry={"target":target,"event":kind,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "elapsed_s":time.perf_counter()-start,**params}
        line=json.dumps(entry,allow_nan=False)
        with logfile.open("a",encoding="utf-8") as f:
            f.write(line+"\n")
        print(line,flush=True)

    record("BEGIN",device=str(device))
    configure_resources(2)
    assert sha("latency-plan.md")==PLANSHA
    raw=read(target,0,T,path)
    scale=SCALE[target]
    stats=fit_stats(segment(raw,0,V))
    stats["center"]=float(np.nanmean(raw["dst"][:V])) if BLIND else 0.
    scale=float(np.nanstd(raw["dst"][:V])) if BLIND else 1.
    manifest={"target":target,"scale_nT":scale,"model_order":ALL_MODEL_NAMES,"config":CFG.to_dict(),
        "outputs_nT":True,"ridge_alpha":100.,"input_sha256":DATASHA,"plan_sha256":PLANSHA,
        "fields":[target,*GLOBAL[1:],"time","B","codes","mlat","mlon","lat","lon"],
        "training_last":str(raw["time"][V-1]),"validation_last":str(raw["time"][-1]),
        "stats":stats,"codes":raw["codes"].tolist(),"python":platform.python_version(),
        "numpy":np.__version__,"pandas":pd.__version__,"torch":torch.__version__,
        "cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),
        "device":torch.cuda.get_device_name() if device.type=="cuda" else "cpu",
        "source_sha256":{str(p.as_posix()):sha(p) for p in [Path("fit.py"),Path("prep.py"),*sorted(Path("src").glob("*.py"))]}}
    config=OUT/f"{target}_config.json"
    if config.exists():
        assert json.loads(config.read_text())==json.loads(json.dumps(manifest))
    write_json(config,manifest)
    data=build(raw,stats,scale,{"train":(0,V),"val":(V,T)})
    tr,va=data.split_indices.values()
    assert [len(tr),len(va)]==[87610,8698] and tr[-1]+3<va[0]-59
    for t in [tr[0],tr[-1],va[0],va[len(va)//2],va[-1]]:
        guard_features(raw,stats,data,t)
    assert np.isnan(data.dh_series[[0,V]]).all()
    np.testing.assert_array_equal(data.index*scale,raw["index"])
    assert np.isfinite(data.labels).all()
    if BLIND:
        assert not data.global_features[:,[0,1,9]].any() and not data.index.any()
    else:
        np.testing.assert_array_equal(data.index[np.r_[tr,va]],raw["dst"][np.r_[tr,va]-1])
    del raw
    gc.collect()
    record("SPLIT",train_n=len(tr),val_n=len(va),train_last_target=int(tr[-1]+3),
           val_first_input=int(va[0]-59),val_last_target=int(va[-1]+3),perturbed_windows=5)
    # Solve and evaluate the deterministic controls in model units, with no selection over alphas.
    x,d,y=build_tabular_index_sw_features(data,tr,12)
    w=LinearRidgeIndexSW._solve(x,y-d[:,None],100.)
    del x,d,y
    ridgefile=path_for(target,"ridge_index_sw",0)
    if not ridgefile.exists():
        np.savez_compressed(ridgefile,W=w)
    with np.load(ridgefile,allow_pickle=False) as f:
        np.testing.assert_array_equal(w,f["W"])
    x,d,y=build_tabular_index_sw_features(data,va,12)
    for model,pred in [("persistence",np.repeat(d[:,None],3,axis=1)),
                       ("ridge_index_sw",LinearRidgeIndexSW._predict_with_w(x,d,w))]:
        h,avg=compute_horizon_rmse(pred.astype(float)*scale,y.astype(float)*scale)
        record("BASELINE",model=model,num_params=w.size if model.startswith("ridge") else 0,
               sha256=sha(ridgefile) if model.startswith("ridge") else None,
               val_rmse_mean3=avg,val_rmse_h=h.tolist())
    del x,d,y
    record("GRAPH_GUARD",n_sampled=graph_guard(data,device),all_missing_checked=True)
    provider=VectorizedBatchProvider(data,CFG,device)
    for seed in SEEDS:
        hashes=[]
        for model in GNN_MODES:
            set_all_seeds(seed)
            net=build_neural_model(model,12,14,CFG)
            hashes.append(hashlib.sha256(b"".join(p.numpy().tobytes() for p in net.state_dict().values())).hexdigest())
        assert len(set(hashes))==1
        record("INIT_GUARD",seed=seed,init_sha256=hashes[0])
    for model in ALL_MODEL_NAMES[2:]:
        for seed in SEEDS:
            path=path_for(target,model,seed)
            if path.with_suffix(".json").exists():
                assert sha(path)==json.loads(path.with_suffix(".json").read_text())["sha256"]
                record("RESUME",model=model,seed=seed)
                continue
            result=train_single_model(model,data,CFG,seed,device,scale,record,provider)
            assert result.val_pred.shape==(len(va),3) and np.isfinite(result.val_pred).all() and result.best_epoch>0
            if model in GNN_MODES:
                assert result.num_params==91387
            np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in result.state_dict.items()})
            entry={"model":model,"seed":seed,"num_params":result.num_params,"best_epoch":result.best_epoch,
                   "val_rmse_mean3":result.best_val_mean_rmse,"val_rmse_h":result.val_rmse_per_h,
                   "train_seconds":result.train_seconds,"sha256":sha(path)}
            write_json(path.with_suffix(".json"),entry)
            record("COMPLETE",**entry)
            del result
    frozen={p.name:sha(p) for p in sorted(CKPT.glob(target+"_*.npz"))}
    assert len(frozen)==19
    write_json(OUT/f"{target}_frozen.json",frozen)
    record("FROZEN",neural=18,analytical=2,
           peak_gpu_allocated_mb=torch.cuda.max_memory_allocated()/1e6 if device.type=="cuda" else None)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target",choices=list(SCALE))
    ap.add_argument("--data",type=Path,default=DATA)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=ap.parse_args()
    fit(args.target,get_device(args.device),args.data)
