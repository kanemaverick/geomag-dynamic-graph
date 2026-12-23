"""Apply fixed weights in three cases. Persist errors, availability and graph counts, never raw observations."""
import argparse
import gc
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from experiment import (OUT, CKPT, MAIN, MODELS, MODES, CFG, SEEDS, STATIC, EXPECTED_MAIN, sha, get_device, read_data, build,
                        cfg_for, configure_resources, checkpoint, build_neural_model, write_json)
from src.dataset import build_tabular_dst_sw_features
from src.models import OBrienMcPherron2000Model, LinearRidgeDstSW
from src.train import VectorizedBatchProvider, predict_neural

EXT=Path("../extdata/hourly_2025.npz")
SUITE=OUT/"inference"
OBS="gnn_dynamic_obs"
PT_HASH={42:"f9be0ae052fcff5d67eb142c26588a4c72c4879c1516c5c134fc10a7438ffccf",
    123:"3825c280cb2886de159c05cbe9e8c81699428583475773c2777086ea519f6f1c",
    456:"280988fc0e3c558af6962ccfb9258492032f98fbc712e2fb8f97f978c68ff330"}


def load_network(model,seed,device,pack):
    name,cfg=cfg_for(model)
    net=build_neural_model(name,12,14,cfg).to(device)
    if model==OBS and pack.is_dir():
        p=pack/f"{OBS}_seed{seed}.pt"
        assert sha(p)==PT_HASH[seed]
        state=torch.load(p,map_location=device,weights_only=True)
    else:
        if model==OBS:
            assert sha(pack)=="660ab9a7b06587ee8b5c443d0f6ead891b98138160a92448925d4116e6d4dcfc"
            with zipfile.ZipFile(pack) as z:
                src=io.BytesIO(z.read(f"seed_{seed}.npz"))
        else:
            src=checkpoint(model,seed)
            assert sha(src)==json.loads(src.with_suffix(".json").read_text())["sha256"]
        with np.load(src,allow_pickle=False) as a:
            state={k:torch.from_numpy(a[k]) for k in a.files}
    net.load_state_dict(state,strict=True)
    return net.eval()


class EvalProvider(VectorizedBatchProvider):
    # Keep t_idx for the permutation anchored at 2012-01-01T00 even for separately processed slices.
    def __init__(self,data,device):
        super().__init__(data,CFG,device)
        self.shift=int((data.time[0]-np.datetime64("2012-01-01T00"))/np.timedelta64(1,"h"))
    def iter_batches(self,*args,**kwargs):
        for b in super().iter_batches(*args,**kwargs):
            b["t_idx"]=b["t_idx"]+self.shift
            yield b


def graph_summary(data,device):
    from src.dataset import compute_dynamic_corr_adj_batch
    ix=data.split_indices["test"]
    out=[]
    dh=torch.as_tensor(data.dh_series,device=device)
    for start in range(0,len(ix),128):
        j=torch.as_tensor(ix[start:start+128],device=device)
        hw=dh[j[:,None]+torch.arange(-11,1,device=device)]
        ss,mask=compute_dynamic_corr_adj_batch(hw,threshold_mode="signed")
        aa,mask2=compute_dynamic_corr_adj_batch(hw,threshold_mode="absolute")
        pos,mask3=compute_dynamic_corr_adj_batch(hw)
        assert torch.equal(mask,mask2) and torch.equal(mask,mask3) and torch.equal(ss.abs(),aa)
        assert torch.equal(ss.clamp(min=0.),pos)
        f=torch.isfinite(hw).double()
        x=hw.nan_to_num().double()
        x=(x-x.sum(1,keepdim=True)/f.sum(1,keepdim=True).clamp(min=1))*f
        count=f.transpose(1,2)@f
        sums=x.transpose(1,2)@f
        var=((x*x).transpose(1,2)@f - sums.square()/count.clamp(min=1)).clamp(min=0.)
        ok=(count>=10)&((var*var.transpose(1,2)).sqrt()>1e-6)
        def n_pairs(v):
            return torch.triu(v.to(torch.int32),diagonal=1).sum((1,2))
        out.append(torch.stack([mask.sum(1).long(),n_pairs(count>=10),n_pairs(ok),
                                n_pairs(ss>0),n_pairs(ss<0)],1).cpu().numpy())
    return np.vstack(out)


@torch.no_grad()
def run_case(case,raw,stats,pack,device):
    data=build(raw,stats)
    idx=data.split_indices["test"]
    y=data.dst[idx[:,None]+np.arange(1,4)]
    graph=graph_summary(data,device)
    provider=EvalProvider(data,device)
    err={}
    for model in MODELS:
        if model=="persistence":
            preds=np.repeat(data.dst[idx,None],3,axis=1)
        elif model=="obrien_mcpherron_2000":
            preds,drivers=OBrienMcPherron2000Model().predict_with_stats(data.dst[idx],data.bz[idx],data.speed[idx],
                data.pressure[idx],CFG.horizons)
        elif model=="ridge_dst_sw":
            x,d,_=build_tabular_dst_sw_features(data,idx,CFG.history_hours)
            with np.load(CKPT/"ridge.npz",allow_pickle=False) as f:
                preds=LinearRidgeDstSW._predict_with_w(x,d,f["W"])
        if model in MODELS[:3]:
            arr=np.stack([preds]*3)
        else:
            tmp=[]
            for seed in SEEDS:
                name,cfg=cfg_for(model)
                net=load_network(model,seed,device,pack)
                p,obs=predict_neural(net,name,provider,"test",cfg,seed)
                np.testing.assert_array_equal(obs,y)
                tmp.append(p)
            arr=np.stack(tmp)
        assert arr.shape==(3,len(idx),3) and np.isfinite(arr).all()
        err[model]=arr.astype("f8")-y[None]
        print("PREDICTED",case,model,len(idx),flush=True)
    # Double precision errors allow exact FP32 prediction reconstruction using authorized Dst.
    np.savez_compressed(SUITE/(case+".npz"),time=data.time[idx],graph=graph,**err)
    return dict(n_issues=len(idx),start_label=str(data.time[idx[0]]),last_label=str(data.time[idx[-1]]),
        n_hours=len(data.time),n_dst_missing=int(np.isnan(data.dst).sum()),
        n_excluded_missing=int(len(data.time)-62-len(idx)),n_stations_any=int(np.isfinite(raw["B"]).all(2).any(0).sum()),
        graph_minima=graph.min(0).tolist(),graph_means=graph.mean(0).tolist(),graph_zero_hours=(graph==0).sum(0).tolist(),
        driver_stats=drivers,file_sha256=sha(SUITE/(case+".npz")))


def main(device,pack):
    configure_resources(2)
    config=json.loads((OUT/"config.json").read_text())
    # Both whitelisted containers have identical arrays, as recorded in the frozen provenance report.
    assert sha(MAIN) in EXPECTED_MAIN and config["input_sha256"] in EXPECTED_MAIN
    assert sha(EXT)=="a92c707479a2c5828e55dc85920d62753c9a8e0be840c0c47223376becda47c8"
    assert config["config"]==json.loads(json.dumps(CFG.to_dict()))
    assert config["additional_threshold_modes"]==MODES and config["plan_sha256"]==sha(Path("additional-plan.md"))
    SUITE.mkdir(exist_ok=True,parents=True)
    r=read_data(MAIN,start="2023-01-01T00")
    e=read_data(EXT)
    assert len(r["dst"])==17544 and len(e["dst"])==8760
    for k in STATIC:
        np.testing.assert_array_equal(r[k],e[k])
    assert r["codes"].tolist()==config["station_order"]
    active=np.isfinite(e["B"]).all(2).any(0)
    assert active.sum()==15
    report={"data_2025_sha256":sha(EXT),"data_qc_sha256":sha(MAIN),"retained_codes":e["codes"][active].tolist(),
            "seeds":SEEDS,"model_order":MODELS,"input_hour_label":"UTC interval start",
            "errors":"prediction minus target, nT. shape = (seed, issue, horizon)",
            "graph_columns":["n_valid","n_common_10","n_nondegenerate","n_positive","n_negative"],
            "source_dynamic_pt_sha256":PT_HASH,"cases":{}}
    for case,raw in (("full_2324",r),("masked_2324",r),("year_2025",e)):
        if case=="masked_2324":
            raw["B"][:,~active,:]=np.nan
        report["cases"][case]=run_case(case,raw,config["stats"],pack,device)
        gc.collect()
    write_json(SUITE/"manifest.json",report)
    with zipfile.ZipFile(OUT/"extension_weights.zip","w") as z:
        files=[OUT/"config.json",CKPT/"ridge.npz"]
        for model in MODELS[3:]:
            if model!=OBS:
                for seed in SEEDS:
                    p=checkpoint(model,seed)
                    files.extend([p,p.with_suffix(".json")])
        for f in files:
            z.write(f,f.relative_to(OUT).as_posix())
        z.writestr("SHA256SUMS","".join(sha(f)+"  "+f.relative_to(OUT).as_posix()+"\n" for f in files))
    with zipfile.ZipFile(OUT/"results.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in sorted(SUITE.glob("*")):
            z.write(f,"inference/"+f.name)
        for f in sorted(CKPT.glob("*.json")):
            z.write(f,"run_records/"+f.name)
        z.write(OUT/"config.json","config.json")
        z.write("training.log","training.log")
        z.write(OUT/"extension_weights.zip","extension_weights.zip")
    print("INFERENCE_DONE",sha(OUT/"results.zip"),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    ap.add_argument("--pack",type=Path,default=Path("../model/exp_gnn_dst/outputs/checkpoints"))
    args=ap.parse_args()
    main(get_device(args.device),args.pack)
