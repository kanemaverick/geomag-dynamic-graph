#!/usr/bin/env python3
"""Fixed post hoc Dst diagnostics. Only requires the released main predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
MODELS=("persistence","obrien_mcpherron_2000","ridge_dst_sw","mlp_dst_sw","nograph_station_gru",
        "gnn_identity","gnn_static_geo","gnn_dynamic_perm","gnn_dynamic_obs")
SEEDS=(42,123,456)


def require(test,why):
    if not test:
        raise ValueError(why)


def compute(predictions):
    grid=pd.date_range("2023-01-01","2025-01-01",freq="h",inclusive="left",tz="UTC")[59:-3]
    truth=None
    pred={}
    for g in pd.read_csv(predictions,chunksize=len(grid),float_precision="round_trip"):
        k=(g.model.iloc[0],int(g.seed.iloc[0]))
        require(k not in pred and g.model.nunique()==g.seed.nunique()==1,"nonunique series")
        require(pd.DatetimeIndex(pd.to_datetime(g.time_utc,utc=True)).equals(grid),"time alignment")
        obs=g[["obs_t","obs_h1","obs_h2","obs_h3"]].to_numpy(float)
        if truth is None:
            truth=obs
            require(np.array_equal(obs[:-1,1:],obs[1:,:-1]),"future alignment")
        require(np.array_equal(truth,obs),"model-dependent labels")
        pred[k]=g[["pred_h1","pred_h2","pred_h3"]].to_numpy(float)
        require(np.isfinite(pred[k]).all() and np.isfinite(obs).all(),"finite")
    require(set(pred)=={(m,s) for m in MODELS for s in SEEDS},"series coverage")
    rows=[]
    for model in MODELS:
        ensemble=np.mean([pred[model,s] for s in SEEDS],axis=0)
        for h,yhat in enumerate(ensemble.T,1):
            y=truth[:,h]
            x=yhat-truth[:,0]
            d=y-truth[:,0]
            if model=="persistence":
                require(np.all(x==0),"persistence drift")
                r=np.nan
            else:
                a,b=x-x.mean(),d-d.mean()
                r=np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))
                require(np.isfinite(r) and abs(r)<=1,"increment correlation")
            err=yhat-y
            tail=err[y<=-100]
            require(len(tail)==198,"unexpected number of target hours")
            sse=np.sum(err**2)
            share=np.sum(tail**2)/sse
            np.testing.assert_allclose(share,1-np.sum(err[y>-100]**2)/sse,rtol=1e-13)
            rows.append(dict(model=model,horizon_h=h,n=len(y),r_increment=r,
                rmse_nT=np.sqrt(sse/len(y)),mae_nT=abs(err).mean(),target_le_nT=-100,
                n_tail=len(tail),tail_rmse_nT=np.sqrt(np.mean(tail**2)),tail_mae_nT=abs(tail).mean(),
                tail_bias_nT=tail.mean(),tail_sse_share=share))
    return pd.DataFrame(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions",type=Path,default=HERE.parent/"model/final_test/predictions_test.csv.gz")
    ap.add_argument("--write",type=Path,help="write new file, default verifies the delivered CSV")
    a=ap.parse_args()
    result=compute(a.predictions)
    if a.write:
        result.to_csv(a.write,index=False,mode="x",na_rep="NA",float_format="%.12g")
    else:
        saved=pd.read_csv(HERE/"increments.csv")
        pd.testing.assert_frame_equal(result,saved,check_dtype=False,rtol=1e-10,atol=1e-11)
        ref=pd.read_csv(HERE.parent/"model/recheck/ensemble_metrics.csv").set_index(["model","horizon"])
        for row in result.itertuples():
            old=ref.loc[(row.model,"h"+str(row.horizon_h))]
            np.testing.assert_allclose([row.n,row.rmse_nT,row.mae_nT],old[["n","rmse_nT","mae_nT"]],atol=1e-8,rtol=0)
        print("PASS model/final_test/predictions_test.csv.gz -> audit/increments.csv and model/recheck/ensemble_metrics.csv")
    print("9 models x 3 horizons, 17482 rows and 198 tail hours each. Persistence increment r undefined.")
    print(result[result.model=="gnn_dynamic_obs"].to_string(index=False))
