"""Additional plan frozen 2026-12-23. Fit only through 2022. No test-period selection."""
import argparse
import dataclasses
import gc
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from offline_dst import CFG, STATIC, SEEDS, GLOBAL, features, fit_stats, read_data, sha
from src.dataset import build_static_geo_base, build_batch_adjacency, build_tabular_dst_sw_features
from src.models import LinearRidgeDstSW
from src.train import (ALL_MODEL_NAMES, configure_resources, get_device, train_single_model,
                       build_neural_model, set_all_seeds)

OUT=Path("outputs")
CKPT=OUT/"weights"
MAIN=Path("../data/hourly_qc.npz")
MODES={"gnn_absolute":"absolute","gnn_signed":"signed"}
MODELS=(*ALL_MODEL_NAMES,*MODES)
EXPECTED_MAIN={"38f557e8b96798c68cb6e76bd4c40f37dd16cde8a8b5b44164f3eef08916c9df",
               "495486a4c548f1b5881b793fb3b936ff25e82c915d1c1ddd1bb22d6417e23c89"}


def cfg_for(model):
    return ("gnn_dynamic_obs",dataclasses.replace(CFG,graph_threshold_mode=MODES[model])) if model in MODES else (model,CFG)


def segment(raw, part):
    return {k:v if k in STATIC else v[part] for k,v in raw.items()}


def complete_indices(dst,lo,hi):
    ix=np.arange(lo+59,hi-3)
    return ix[np.isfinite(dst[ix[:,None]+np.arange(4)]).all(1)]


def build(raw, stats, training=False):
    # Use identical scalar formulas in bounded chunks, with 59 h overlap for trailing medians.
    n=len(raw["time"])
    a=np.empty((n,68,12),np.float32)
    g=np.empty((n,14),np.float32)
    d=np.empty((n,68),np.float32)
    for i in range(0,n,2400):
        lo=max(i-59,0)
        end=min(i+2400,n)
        block=features(segment(raw,slice(lo,end)),stats)
        for output,x in zip([a,g,d],block):
            output[i:end]=x[i-lo:]
        del block
    dst=raw["dst"].astype("f4")
    if training:
        cut=np.searchsorted(raw["time"],np.datetime64(CFG.val_start))
        splits={"train":complete_indices(dst,0,cut),"val":complete_indices(dst,cut,n),"test":np.array([],int)}
        assert [len(x) for x in splits.values()]==[87610,8698,0]
        assert raw["time"][-1]==np.datetime64("2022-12-31T23")
    else:
        splits={"test":complete_indices(dst,0,n)}
    return SimpleNamespace(time=raw["time"],node_features=a,global_features=g,dh_series=d,
        static_geo_adj=build_static_geo_base(raw["lat"].astype("f4"),raw["lon"].astype("f4"),3500.),
        split_indices=splits,**{k:raw[k].astype("f4") for k in GLOBAL})


def checkpoint(model,seed):
    return CKPT/f"{model}_{seed}.npz"


def init_hash(model,seed):
    name,cfg=cfg_for(model)
    set_all_seeds(seed)
    m=build_neural_model(name,12,14,cfg)
    return hashlib.sha256(b"".join(t.numpy().tobytes() for t in m.state_dict().values())).hexdigest()


def check_graph(data,device):
    # Real training windows only, including missing pairs.
    j=torch.as_tensor(data.split_indices["train"][::1000],device=device)
    hw=torch.as_tensor(data.dh_series,device=device)[j[:,None]+torch.arange(-11,1,device=device)]
    args=("dynamic_obs",hw,torch.empty(0),j)
    aa,ma=build_batch_adjacency(*args,cfg_for("gnn_absolute")[1])
    ss,ms=build_batch_adjacency(*args,cfg_for("gnn_signed")[1])
    assert torch.equal(ma,ms) and torch.equal(aa,ss.abs()) and torch.isfinite(aa).all()
    assert (ss<0).any() and (ss>0).any()
    print("GUARD",len(j),"real training windows. abs(signed) equals absolute, negative ordered edges",int((ss<0).sum()))


def write_json(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)


def run(device):
    configure_resources(2)
    CKPT.mkdir(parents=True,exist_ok=True)
    assert sha(MAIN) in EXPECTED_MAIN
    raw=read_data(MAIN,end="2022-12-31T23")
    stats=fit_stats(segment(raw,slice(0,87672)))
    manifest={"model_order":MODELS,"config":CFG.to_dict(),"additional_threshold_modes":MODES,
        "degree":"sum of absolute retained incident weights plus valid self-loop",
        "stats":stats,"station_order":raw["codes"].tolist(),"training_end":"2021-12-31T23",
        "validation_end":"2022-12-31T23","input_sha256":sha(MAIN),"plan_sha256":sha(Path("additional-plan.md")),
        "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"torch":torch.__version__,
        "cuda":torch.version.cuda,"device":torch.cuda.get_device_name() if device.type=="cuda" else "cpu"}
    if (OUT/"config.json").exists():
        assert json.loads((OUT/"config.json").read_text())==json.loads(json.dumps(manifest))
    write_json(OUT/"config.json",manifest)
    print("SETUP",manifest["plan_sha256"],manifest["device"],"train+validation only",flush=True)
    data=build(raw,stats,True)
    del raw
    gc.collect()
    check_graph(data,device)
    for seed in SEEDS:
        assert len({init_hash(m,seed) for m in MODELS if m.startswith("gnn_")})==1
    print("GUARD initialization equality all GNN variants, seeds",SEEDS,flush=True)
    # The observed dynamic graph uses the existing three checkpoint files at inference.
    for model in ("gnn_identity","gnn_static_geo","gnn_dynamic_perm","nograph_station_gru",
                  "mlp_dst_sw","gnn_absolute","gnn_signed"):
        for seed in SEEDS:
            path=checkpoint(model,seed)
            log=path.with_suffix(".json")
            if log.exists():
                assert sha(path)==json.loads(log.read_text())["sha256"]
                print("RESUME",model,seed)
                continue
            name,cfg=cfg_for(model)
            result=train_single_model(name,data,cfg,seed,device,eval_test=False,keep_state_dict=True)
            assert result.test_pred is None and result.val_pred.shape==(8698,3) and np.isfinite(result.val_pred).all()
            assert result.best_epoch>0
            if model.startswith("gnn_"):
                assert result.num_params==91387
            np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in result.state_dict.items()})
            entry={"model":model,"seed":seed,"num_params":result.num_params,"best_epoch":result.best_epoch,
                   "val_rmse_mean3":result.best_val_mean_rmse,"val_rmse_h":result.val_rmse_per_h,
                   "train_seconds":result.train_seconds,"sha256":sha(path),"init_sha256":init_hash(model,seed)}
            write_json(log,entry)
            print("COMPLETE",json.dumps(entry),flush=True)
            del result
    # The original alpha=100 was frozen on validation. Solve once and share the deterministic coefficients.
    x,d,y=build_tabular_dst_sw_features(data,data.split_indices["train"],CFG.history_hours)
    w=LinearRidgeDstSW._solve(x,y-d[:,None],100.)
    np.savez_compressed(CKPT/"ridge.npz",W=w)
    print("RIDGE",w.size,sha(CKPT/"ridge.npz"),flush=True)
    print("TRAINING_DONE",21,"neural runs and one fixed-alpha solve",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=ap.parse_args()
    run(get_device(args.device))
