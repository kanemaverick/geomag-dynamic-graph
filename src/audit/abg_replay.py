"""Optional paired CPU rerun from authorized QC1+2. Writes model differences, never station data."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.dont_write_bytecode=True
import numpy as np

GRID=np.arange("2023-01-01","2025-01-01",dtype="datetime64[h]")
IX=np.arange(59,len(GRID)-3)
SEEDS=(42,123,456)
PRED="model/final_test/predictions_test.csv.gz"
PACK="model/offline_dst.zip"
CODE="model/code/exp_gnn_dst/"


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def load(root,qc,off,torch):
    with np.load(qc,allow_pickle=False) as z:
        times=z["time"].astype("datetime64[h]")
        need(np.array_equal(times,np.arange("2012-01-01","2025-01-01",dtype="datetime64[h]")),"UTC")
        r={k:z[k] for k in off.STATIC}
        r.update({k:z[k][-len(GRID):].copy() for k in ("time",*off.GLOBAL)})
    # Skip the training and validation station values, stream only test hours.
    with zipfile.ZipFile(qc) as z,z.open("B.npy") as f:
        need(np.lib.format.read_magic(f)==(1,0),"QC format")
        shape,order,dtype=np.lib.format.read_array_header_1_0(f)
        need(shape==(len(times),68,3) and not order and dtype==np.dtype("<f8"),"QC dimensions")
        f.seek((len(times)-len(GRID))*68*3*8,1)
        r["B"]=np.frombuffer(f.read(),dtype=dtype).reshape(len(GRID),68,3)
    with zipfile.ZipFile(root/PACK) as z:
        sums={line[66:]:line[:64] for line in z.read("SHA256SUMS").decode().splitlines()}
        def member(key):
            buf=z.read(key)
            need(hashlib.sha256(buf).hexdigest()==sums[key],"weights checksum")
            return buf
        meta=json.loads(member("preprocessing.json"))
        codes=r["codes"].tolist()
        need(codes==meta["station_order"] and len(set(codes))==68 and "ABG" in codes
             and not (set(codes)&{"HER","HON","KAK","SJG"}),"station roster")
        need(meta["fit_interval_start_labels_utc"]==["2012-01-01T00","2021-12-31T23"] and
             meta["config"]==json.loads(json.dumps(off.CFG.to_dict())),"frozen preprocessing")
        for k in ("mlat","mlon"):
            np.testing.assert_array_equal(r[k].astype("f4"),np.asarray(meta[k],"f4"))
        models={}
        for s in SEEDS:
            with np.load(io.BytesIO(member(f"seed_{s}.npz")),allow_pickle=False) as w:
                m=off.StationGNN(12,14,off.CFG).cpu()
                m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files},strict=True)
                need(sum(p.numel() for p in m.parameters())==91387,"model size")
                models[s]=m.eval()
    return r,codes.index("ABG"),meta["stats"],models


def infer(r,j,norm,models,off):
    # Retain 59 hours before the first t of each chunk. Both branches use the same batches.
    other=np.arange(68)!=j
    for start in range(0,len(IX),336):
        end=min(start+336,len(IX))
        a={k:r[k] for k in off.STATIC}
        a.update({k:r[k][start:end+59] for k in ("time","B",*off.GLOBAL)})
        b=dict(a)
        b["B"]=a["B"].copy()
        b["B"][:,j]=np.nan
        f,g=off.features(a,norm),off.features(b,norm)
        need(np.array_equal(f[1],g[1]) and np.array_equal(f[0][:,other],g[0][:,other])
             and np.array_equal(f[2][:,other],g[2][:,other],equal_nan=True),"other inputs")
        need(not g[0][:,j,:9].any() and np.isnan(g[2][:,j]).all(),"masked features")
        xy=np.isfinite(a["B"][:,:,:2]).all(axis=2)
        dh_ok=xy[1:]&xy[:-1]
        for lo in range(start,end,24):
            idx=IX[lo:min(lo+24,end)]-start
            u,m,adj=off.batch(models,a,f,idx)
            v,masked,new=off.batch(models,b,g,idx)
            num=dh_ok[idx[:,None]+np.arange(-12,0)].sum(axis=1)
            need(np.array_equal(m,num>=10) and not masked[:,j].any() and
                 np.array_equal(masked[:,other],m[:,other]),"independent 12-step mask")
            need(not new[:,j,:].any() and not new[:,:,j].any() and
                 np.array_equal(adj[:,other][:,:,other]>0,new[:,other][:,:,other]>0),"edge support")
            off_rows=m[:,j]==0
            need(np.array_equal(adj[off_rows],new[off_rows]),"inactive adjacency")
            # No rounded comparisons on the negative control.
            need(np.array_equal(u[:,off_rows],v[:,off_rows]),"inactive changed predictions")
            degree=(adj[:,j,other]>0).sum(axis=1)
            history=xy[idx[:,None]+np.arange(-59,1),j].any(axis=1)
            for n,t in enumerate(idx):
                yield (start+t,int(history[n]),int(num[n,j]),int(m[n].sum()),int(degree[n]),
                       u[:,n].astype(float),v[:,n].astype(float))
        if start%3360==0 or end==len(IX):
            print("paired CPU windows",end,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1],help="evidence directory")
    ap.add_argument("--qc",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True,help="new folder outside evidence")
    args=ap.parse_args()
    root,out=args.root.resolve(),args.out.resolve()
    need(not out.exists() and root not in out.parents and __debug__,"new output and enabled assertions required")
    paths=[PRED,PACK,CODE+"scripts/offline_dst.py"]+[CODE+"src/"+k+".py" for k in ("__init__","config","dataset","models","train")]
    ck=json.loads((root/"model/checksums.json").read_bytes())
    hashes={k:sha(root/k) for k in paths}
    for k,d in hashes.items():
        need(d==ck[k[6:]]["sha256"],"model source "+k)
    qc_hash=sha(args.qc)
    meta=json.loads((root/"model/logs/provenance.json").read_bytes())
    need(qc_hash in (meta["local_qc_file"],meta["remote_qc_file"]),"QC1+2 SHA-256")
    hashes["hourly_qc.npz"]=qc_hash
    sys.path.insert(0,str(root/CODE/"scripts"))
    import offline_dst as off
    import torch
    import pandas as pd
    off.configure_resources(1)
    need(torch.get_num_threads()==torch.get_num_interop_threads()==1,"CPU threads")
    print("CPU only, threads 1, Python",sys.version.split()[0],"NumPy",np.__version__,
          "pandas",pd.__version__,"torch",torch.__version__,flush=True)
    r,j,norm,models=load(root,args.qc,off,torch)
    valid=np.isfinite(r["B"][:,j])
    print("ABG XYZ complete 2023, 2024",int(valid[:8760].all(1).sum()),int(valid[8760:].all(1).sum()))
    need(not valid[8760:].any(),"unexpected 2024 ABG")
    base=np.full((len(IX),3,3),np.nan)
    for group in pd.read_csv(root/PRED,chunksize=len(IX),float_precision="round_trip"):
        if group.model.iloc[0]!="gnn_dynamic_obs":
            continue
        k=SEEDS.index(int(group.seed.iloc[0]))
        need(group.model.nunique()==group.seed.nunique()==1 and np.isnan(base[:,k]).all(),"seed")
        need(np.array_equal(pd.to_datetime(group.time_utc,utc=True).dt.tz_localize(None).to_numpy(),GRID[IX]),"clock")
        np.testing.assert_array_equal(group[["obs_t","obs_h1","obs_h2","obs_h3"]],r["dst"][IX[:,None]+np.arange(4)])
        base[:,k]=group[["pred_h1","pred_h2","pred_h3"]].to_numpy(float)
    need(np.isfinite(base).all(),"archive coverage")
    out.mkdir()
    start=time.perf_counter()
    with (out/"abg_deltas.csv").open("x",encoding="utf-8",newline="") as f,torch.inference_mode():
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["t_start_utc","history60_xy","valid_dh12","nodes","abg_degree"]+
                   [f"{k}_{s}_h{h}" for k in ("cpu_minus_gpu","drop_minus_cpu") for s in SEEDS for h in (1,2,3)])
        for i,(t,hist,n,count,degree,u,v) in enumerate(infer(r,j,norm,models,off)):
            need(t==IX[i],"chunk clock")
            w.writerow([str(GRID[t])+":00Z",hist,n,count,degree,*(u-base[i]).ravel().tolist(),*(v-u).ravel().tolist()])
    need(i+1==len(IX),"coverage")
    hashes["abg_deltas.csv"]=sha(out/"abg_deltas.csv")
    hashes["abg_replay.py"]=sha(Path(__file__))
    with (out/"abg_sources.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["source","sha256"])
        w.writerows(hashes.items())
    print("PASS all paired forecasts and independent masks, elapsed %.2f s"%(time.perf_counter()-start))


if __name__=="__main__":
    main()
