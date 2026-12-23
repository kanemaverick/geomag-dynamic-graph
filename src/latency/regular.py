"""Extract same-hour controls from the sealed regular forecast table; keep no original series."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from protocol import THRESHOLD,GRID,SEEDS,crossed
from score import sha

EXPECTED="4fc8e07a47663c18a8b1a7b82158b497aea0790996b07ebd22bc2f45b4d74879"
NAMES=("persistence","ridge_dst_sw","mlp_dst_sw","nograph_station_gru","gnn_identity","gnn_static_geo",
       "gnn_dynamic_perm","gnn_dynamic_obs")


def extract(p,out):
    assert sha(p)==EXPECTED
    ix=np.arange(59,len(GRID)-3)
    index={str(GRID[t])+":00:00Z":k for k,t in enumerate(ix)}
    pred=np.full((8,3,len(ix),3),np.nan)
    obs=np.full((len(ix),3),np.nan)
    with gzip.open(p,"rt",encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            m=row["model"]
            if m=="obrien_mcpherron_2000":
                continue
            i=NAMES.index(m)
            k=SEEDS.index(int(row["seed"]))
            j=index[row["time_utc"]]
            assert np.isnan(pred[i,k,j,0])
            y=[float(row[f"obs_h{h}"]) for h in range(1,4)]
            if np.isfinite(obs[j,0]):
                assert obs[j].tolist()==y
            obs[j]=y
            pred[i,k,j]=[float(row[f"pred_h{h}"]) for h in range(1,4)]
    assert np.isfinite(pred).all() and np.isfinite(obs).all()
    ens=pred.mean(1)
    signal=np.stack([crossed(t,np.concatenate([pred[-1],ens[-1:]],axis=0)) for t in THRESHOLD])
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/"regular.npz",absolute_errors=np.abs(ens-obs),signals=signal,
        regular_models=np.array(NAMES),indices=ix,source_sha256=np.array(EXPECTED))
    print("REGULAR",len(ix),sha(out/"regular.npz"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file",type=Path,default=Path("../model/final_test/predictions_test.csv.gz"))
    ap.add_argument("--out",type=Path,default=Path("outputs"))
    args=ap.parse_args()
    extract(args.file,args.out)
