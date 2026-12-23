"""Optional replay of the six frozen dynamic graphs in a research area with original inputs."""
import argparse
from pathlib import Path
import numpy as np
import torch
from predict import network,load_json
from prep import CFG,CKPT,DATA,OUT,SEEDS,SCALE,T,END,read,build,path_for,sha
from src.train import configure_resources,get_device,VectorizedBatchProvider,predict_neural


def replay(target,device,path):
    cfg=load_json(OUT/f"{target}_config.json")
    weights=load_json(OUT/f"{target}_frozen.json")
    raw=read(target,T,END,path)
    data=build(raw,cfg["stats"],SCALE[target],{"test":(0,END-T)},origin=T)
    provider=VectorizedBatchProvider(data,CFG,device)
    with np.load(OUT/f"{target}_evidence.npz",allow_pickle=False) as f:
        ix=f["indices"]
        ref=f["errors"][-1]
        assert f["models"][-1]=="gnn_dynamic_obs"
    np.testing.assert_array_equal(ix,data.split_indices["test"])
    y=raw["index"][ix[:,None]+np.arange(1,4)]
    for i,seed in enumerate(SEEDS):
        m="gnn_dynamic_obs"
        p=path_for(target,m,seed)
        assert sha(p)==weights[p.name]
        net=network(target,m,seed,device)
        ans,_=predict_neural(net,m,provider,"test",CFG,seed)
        delta=(ans.astype(float)*SCALE[target]-y)-ref[i]
        print(target,seed,"max absolute discrepancy in nT",np.abs(delta).max())
        assert np.isfinite(delta).all()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=DATA)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=ap.parse_args()
    configure_resources(2)
    for t in SCALE:
        replay(t,get_device(args.device),args.data)
