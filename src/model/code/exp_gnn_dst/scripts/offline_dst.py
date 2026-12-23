"""Reconstruct preprocessing, export plain tensors or forecast from completed hours only."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ExperimentConfig
from src.dataset import build_batch_adjacency, compute_mlt_sin_cos
from src.models import StationGNN
from src.train import configure_resources

CFG = ExperimentConfig()
GLOBAL = ("dst", "bz", "speed", "density", "pressure")
STATIC = ("codes", "mlat", "mlon", "lat", "lon")
SEEDS = (42,123,456)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def read_data(path, start=None, end=None):
    with np.load(path, allow_pickle=False) as z:
        t = z["time"].astype("datetime64[h]")
        assert np.all(np.diff(t) == np.timedelta64(1,"h"))
        lo = np.searchsorted(t, np.datetime64(start,"h")) if start else 0
        hi = np.searchsorted(t, np.datetime64(end,"h"), side="right") if end else len(t)
        raw = {k: z[k] for k in STATIC}
        raw.update({k: z[k][lo:hi].copy() for k in (*GLOBAL, "time", "B")})
        assert len(raw["time"]) >= 60
        return raw


def channel(raw, i):
    b = raw["B"]
    x = b[:,:,i].astype(np.float64, copy=False) if i < 3 else np.sqrt(b[:,:,0]**2 + b[:,:,1]**2)
    d = np.diff(x, axis=0, prepend=np.nan).astype(np.float32)
    med = pd.DataFrame(x).rolling(48, min_periods=6).median().to_numpy()
    return (x-med).astype(np.float32), d


def globals_raw(raw):
    dst,bz,v,n,p = [raw[k].astype(np.float32) for k in GLOBAL]
    bs = np.maximum(0., -bz)
    return [dst,np.diff(dst,prepend=np.float32(np.nan)),bz,v,n,p,bs,v*bs*1e-3,np.sqrt(np.maximum(0.,p))]


def stats(x):
    finite = x[np.isfinite(x)]
    if not len(finite):
        return [0.,1.]
    s = float(finite.std())
    return [float(finite.mean()), s if s > 1e-6 else 1.]


def fit_stats(train):
    node = [None] * 8
    for i,(a,d) in enumerate(((0,3),(1,4),(2,5),(6,7))):
        anom, diff = channel(train, i)
        node[a],node[d] = stats(anom),stats(diff)
        del anom,diff
    return {"node":node,"global":[stats(x) for x in globals_raw(train)]}


def features(raw, norm):
    def z(x, ms):
        return np.where(np.isfinite(x),np.clip((x-ms[0])/ms[1],-25.,25.),0.).astype(np.float32)
    node = [None]*8
    for i,(a,d) in enumerate(((0,3),(1,4),(2,5),(6,7))):
        anom, diff = channel(raw, i)
        node[a],node[d] = z(anom,norm["node"][a]),z(diff,norm["node"][d])
    valid = np.isfinite(raw["B"]).all(axis=2).astype(np.float32)
    mlat = np.broadcast_to(raw["mlat"].astype(np.float32)[None,:]/90., valid.shape)
    node += [valid,mlat,*compute_mlt_sin_cos(raw["time"],raw["mlon"].astype(np.float32))]
    glob = [z(x,ms) for x,ms in zip(globals_raw(raw), norm["global"])]
    glob += [np.isfinite(raw[k]).astype(np.float32) for k in GLOBAL]
    return np.stack(node,-1), np.stack(glob,-1), diff


def export(data, ckpt, pack):
    assert sha(data) in ("38f557e8b96798c68cb6e76bd4c40f37dd16cde8a8b5b44164f3eef08916c9df",
                         "495486a4c548f1b5881b793fb3b936ff25e82c915d1c1ddd1bb22d6417e23c89")
    raw = read_data(data, end="2021-12-31T23")
    assert len(raw["time"]) == 87672 and len(raw["codes"]) == 68
    obj = {"format":"StationGNN-dynamic_obs-v1", "config":CFG.to_dict(), "stats":fit_stats(raw),
           "station_order":raw["codes"].tolist(), "fit_interval_start_labels_utc":["2012-01-01T00","2021-12-31T23"],
           "node_fields":["X_anom","Y_anom","Z_anom","dX","dY","dZ","H_anom","dH"],
           "global_fields":["dst","ddst","bz","speed","density","pressure","Bs","Ey","sqrtP"],
           "stats_order":["mean","population_std"],"mlat":raw["mlat"].tolist(),"mlon":raw["mlon"].tolist(),
           "coordinate_system":"IGRF-13 centered dipole 2020.0", "hour_labels":"interval_start_utc"}
    pack.mkdir(parents=True,exist_ok=True)
    assert not any(pack.iterdir()), "Use a fresh output directory"
    (pack/"preprocessing.json").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    for seed in SEEDS:
        path = ckpt / f"gnn_dynamic_obs_seed{seed}.pt"
        weights = torch.load(path, map_location="cpu", weights_only=True)
        m = StationGNN(12,14,CFG)
        m.load_state_dict(weights, strict=True)
        arrays = {k:v.detach().numpy() for k,v in m.state_dict().items()}
        assert sum(v.size for v in arrays.values()) == 91387
        assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in arrays.values())
        np.savez_compressed(pack / f"seed_{seed}.npz",**arrays)
        print(seed,path.stat().st_size,sha(path),len(arrays),sum(v.size for v in arrays.values()))
    lines = [sha(p)+"  "+p.name+"\n" for p in sorted(pack.iterdir())]
    (pack/"SHA256SUMS").write_text("".join(lines),encoding="utf-8")


def load(pack, raw):
    lines = (pack/"SHA256SUMS").read_text().splitlines()
    expected = {f"seed_{s}.npz" for s in SEEDS} | {"preprocessing.json"}
    checks = {row[66:]:row[:64] for row in lines}
    if set(checks) != expected or any(sha(pack/f) != checks[f] for f in expected):
        raise ValueError("Incomplete or changed parameter files")
    cfg = json.loads((pack/"preprocessing.json").read_text())
    assert cfg["config"] == json.loads(json.dumps(CFG.to_dict()))
    assert raw["codes"].tolist() == cfg["station_order"]
    for k in ("mlat","mlon"):
        np.testing.assert_array_equal(raw[k].astype("f4"),np.asarray(cfg[k],"f4"))
    models = {}
    for s in SEEDS:
        with np.load(pack/f"seed_{s}.npz", allow_pickle=False) as f:
            m = StationGNN(12,14,CFG)
            m.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
            models[s] = m.eval()
    return cfg["stats"],models


@torch.no_grad()
def batch(models, raw, x, idx, audit=False):
    node,glob,dh = x
    win = idx[:,None]+np.arange(-11,1)
    xn,xg,hw = [torch.from_numpy(a[win]) for a in (node,glob,dh)]
    t = torch.from_numpy(idx)
    dst = torch.from_numpy(raw["dst"].astype(np.float32))
    d = dst[t]
    hist = dst[win]
    delta = torch.where(torch.isfinite(hist),hist,d[:,None])-d[:,None]
    static = torch.empty(0)
    adj, mask = build_batch_adjacency("dynamic_obs",hw,static,t,CFG)
    assert torch.isfinite(adj).all() and (adj >= 0).all()
    if audit:
        from src.dataset import build_static_geo_base
        geo = torch.from_numpy(build_static_geo_base(raw["lat"].astype("f4"),raw["lon"].astype("f4"),3500.))
        assert torch.equal(mask, (torch.isfinite(hw).sum(1)>=10).float())
        for mode in ("identity","static_geo","dynamic_perm"):
            alt, other = build_batch_adjacency(mode,hw,geo,t,CFG)
            assert torch.equal(other,mask) and torch.isfinite(alt).all() and (alt>=0).all()
    pred = np.stack([m(xn,xg,adj,mask,d,delta).numpy() for m in models.values()])
    assert np.isfinite(pred).all()
    return pred,mask.numpy(),adj.numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data",type=Path)
    ap.add_argument("pack",type=Path)
    ap.add_argument("--export-from",type=Path)
    ap.add_argument("--end-label",help="Last completed hour, UTC interval start YYYY-MM-DDTHH")
    args = ap.parse_args()
    configure_resources(2)
    if args.export_from:
        export(args.data,args.export_from,args.pack)
    else:
        with np.load(args.data,allow_pickle=False) as f:
            end = np.datetime64(args.end_label,"h") if args.end_label else f["time"][-1]
        raw = read_data(args.data,str(end-np.timedelta64(59,"h")),str(end))
        assert len(raw["time"]) == 60 and raw["time"][-1] == end and np.isfinite(raw["dst"][-1])
        norm, models = load(args.pack,raw)
        p,mask,_ = batch(models,raw,features(raw,norm),np.array([59]))
        print(json.dumps(dict(issue_end_utc=str(end+np.timedelta64(1,"h"))+"Z",valid_end_utc=[str(end+np.timedelta64(h+1,"h"))+"Z" for h in [1,2,3]],
            valid_stations=int(mask.sum()),ensemble_nT=p[:,0,:].mean(0).tolist(),per_seed_nT=dict(zip(SEEDS,p[:,0,:].tolist())))))
