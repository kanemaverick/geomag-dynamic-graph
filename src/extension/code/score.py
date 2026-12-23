"""Compute all prespecified comparisons from prediction errors, using licensed Dst locally only."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from alarms import calendar,verify
from blocks import HORIZONS,layout,resampled_rmse,contrast

MAIN=Path("../data/hourly_qc.npz")
EXT=Path("../extdata/hourly_2025.npz")
OLD=Path("../../evidence/model/final_test")
SEEDS=(42,123,456)
OBS="gnn_dynamic_obs"
CASES=("full_2324","masked_2324","year_2025")


def sha(path):
    with path.open("rb") as f:
        digest=hashlib.sha256()
        for part in iter(lambda:f.read(1024*1024),b""):
            digest.update(part)
        return digest.hexdigest()


def labels(case):
    with np.load(MAIN,allow_pickle=False) as z:
        ts=z["time"]
        y=z["dst"]
    if case=="year_2025":
        with np.load(EXT,allow_pickle=False) as z:
            assert ts[-1]+np.timedelta64(1,"h")==z["time"][0]
            return z["time"],z["dst"],y[-24:]
    lo=np.searchsorted(ts,np.datetime64("2023-01-01T00"))
    return ts[lo:],y[lo:],y[lo-24:lo]


def expected_ix(y):
    ok=np.isfinite(np.lib.stride_tricks.sliding_window_view(y,4)).all(1)
    ok[:59]=False
    return np.flatnonzero(ok)


def metrics(err,y,base):
    mse=(err**2).mean(0)
    rmse=np.sqrt(mse)
    skill=1-mse/base
    skill_rmse=1-rmse/np.sqrt(base)
    corr=[np.corrcoef(v,w)[0,1] for v,w in zip(y.T,(y+err).T)]
    z=np.column_stack([rmse,np.abs(err).mean(0),corr,skill,skill_rmse,err.mean(0)])
    return np.vstack([z,z.mean(0)])


def reference_check(preds, times, y, weights_dir):
    # Compare archived float32 forecasts, including all models and seeds, by UTC label.
    old=pd.read_csv(OLD/"predictions_test.csv.gz",dtype={"model":"category"})
    main=pd.read_csv(OLD/"metrics_per_seed.csv").set_index(["model","seed"])
    out=[]
    for (m,s),g in old.groupby(["model","seed"],observed=True,sort=False):
        g=g.sort_values("time_utc")
        t=pd.to_datetime(g.time_utc,utc=True).dt.tz_localize(None).to_numpy().astype("datetime64[h]")
        np.testing.assert_array_equal(t,times)
        np.testing.assert_array_equal(g[["obs_h1","obs_h2","obs_h3"]].to_numpy(),y)
        archived=g[["pred_h1","pred_h2","pred_h3"]].to_numpy(dtype="f4").astype("f8")
        p=preds[m][SEEDS.index(s)]
        delta=p-archived
        a=np.sqrt(((p-y)**2).mean(0))
        b=np.sqrt(((archived-y)**2).mean(0))
        log=weights_dir/f"{m}_{s}.json"
        record=json.loads(log.read_text()) if log.exists() else {}
        orig=main.loc[(m,s)]
        epoch=record.get("best_epoch",np.nan)
        val=record.get("val_rmse_mean3",np.nan)
        how="retrained" if record else ("reused_weights" if m==OBS else ("fixed_alpha_solve" if m=="ridge_dst_sw" else "formula"))
        out.append(dict(model=m,seed=s,method=how,original_best_epoch=orig.best_epoch,rebuild_best_epoch=epoch,
                 original_val=orig.val_rmse_mean3,rebuild_val=val,n=len(t),n_predictions=delta.size,
                 nonidentical_values=np.count_nonzero(delta),mean_abs_nT=abs(delta).mean(),max_abs_nT=abs(delta).max(),
                 original_rmse_mean3=b.mean(),rebuild_rmse_mean3=a.mean(),difference_mean3=(a-b).mean()))
    assert len(out)==27
    return pd.DataFrame(out)


def save(rows,dst):
    pd.DataFrame(rows).to_csv(dst,index=False,float_format="%.13g",lineterminator="\n")


def compare_configs(results,dest):
    logs=[json.loads(p.read_text()) for p in sorted((results/"run_records").glob("*.json"))]
    assert len(logs)==21
    f=pd.DataFrame(logs)
    for i in range(3):
        f[f"val_h{i+1}"]=f.val_rmse_h.str[i]
    f=f.drop(columns="val_rmse_h")
    assert f[f.model.str.startswith("gnn_")].groupby("seed").init_sha256.nunique().eq(1).all()
    save(f,dest/"training_summary.csv")
    lines=(results/"training.log").read_text().splitlines()
    assert sum(l.startswith("COMPLETE ") for l in lines)==21
    epochs=[l.split()[1:] for l in lines if l.startswith("EPOCH ")]
    f=pd.DataFrame(epochs,columns=["model_base","threshold_mode","seed","epoch","lr","val_h1","val_h2","val_h3","val_mean3"])
    f["model"]=f.model_base
    for mode in ["absolute","signed"]:
        f.loc[f.threshold_mode==mode,"model"]="gnn_"+mode
    for rec in logs:
        s=f[(f.model==rec["model"])&(f.seed==str(rec["seed"]))]
        assert s.epoch.astype(int).tolist()==list(range(1,len(s)+1))
        incumbent=float("inf")
        for row in s.itertuples():
            if float(row.val_mean3)<incumbent-1e-5:
                incumbent=float(row.val_mean3)
                best=int(row.epoch)
        # Validation checkpoint chosen by original training code, never by the held-out table.
        assert best==rec["best_epoch"] and len(s)==min(30,best+9)
    save(f,dest/"training_epochs.csv")


def run(results,dest):
    dest.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((results/"inference/manifest.json").read_text())
    assert manifest["data_2025_sha256"]==sha(EXT)
    config=json.loads((results/"config.json").read_text())
    assert config["plan_sha256"]==sha(Path("additional-plan.md"))
    assert manifest["seeds"]==list(SEEDS) and len(manifest["model_order"])==11
    compare_configs(results,dest)
    metrics_rows=[]
    warning=[]
    ledger=[]
    event_list=[]
    coverage=[]
    boot=[]
    plans=[]
    moments=[]
    stored={}
    oldidx=None
    for case in CASES:
        dates,dst,prev=labels(case)
        ix=expected_ix(dst)
        y=dst[ix[:,None]+np.arange(1,4)].astype("f8")
        t=dates[ix]
        src=results/f"inference/{case}.npz"
        assert sha(src)==manifest["cases"][case]["file_sha256"]
        with np.load(src,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["time"],t)
            errors={m:z[m].astype("f8") for m in manifest["model_order"]}
            graph=z["graph"]
        assert all(e.shape==(3,len(t),3) and np.isfinite(e).all() for e in errors.values())
        assert graph.shape==(len(t),5)
        assert np.all((graph[:,3]+graph[:,4]<=graph[:,2])&(graph[:,2]<=graph[:,1]))
        np.testing.assert_array_equal(errors["persistence"][0]+y,np.repeat(dst[ix,None],3,axis=1))
        if case=="full_2324":
            check=reference_check({m:e+y for m,e in errors.items()},t,y,results/"run_records")
            save(check,dest/"reconstruction_27.csv")
            print("Aligned predictions",check.n_predictions.sum(),"different",check.nonidentical_values.sum(),
                  "max abs nT",check.max_abs_nT.max())
            oldidx=ix
            fixed={m:errors[m] for m in list(errors)[:4]}
        elif case=="masked_2324":
            np.testing.assert_array_equal(ix,oldidx)
            for m,e in fixed.items():
                np.testing.assert_array_equal(e,errors[m])
        cov=dict(case=case,n_segment_hours=len(dst),n_issues=len(ix),missing_dst=int((~np.isfinite(dst)).sum()),
                 removed_by_missing=len(dst)-62-len(ix),n_zero_positive=int((graph[:,3]==0).sum()),
                 n_zero_signed=int(((graph[:,3]+graph[:,4])==0).sum()),
                 n_any_negative=int((graph[:,4]>0).sum()),n_no_pairs=int((graph[:,2]==0).sum()))
        for k,name in enumerate(manifest["graph_columns"]):
            for label,fun in [("mean",np.mean),("min",np.min),("max",np.max),("median",np.median)]:
                cov[f"{name}_{label}"]=fun(graph[:,k])
        coverage.append(cov)
        print(case,len(ix),"valid nodes",graph[:,0].mean(),"zero pairs",cov["n_no_pairs"],"zero edges",cov["n_zero_positive"])
        pd.DataFrame(dict(time_start_utc=np.datetime_as_string(t,unit="h",timezone="UTC"),
                          issue_end_utc=np.datetime_as_string(t+np.timedelta64(1,"h"),unit="h",timezone="UTC"),
                          **dict(zip(manifest["graph_columns"],graph.T)))).to_csv(
                          dest/(case+"_graph.csv.gz"),index=False,compression={"method":"gzip","mtime":0})
        calendars=[calendar(dst,prev,dates,ix,thr) for thr in [-50,-100]]
        for c in calendars:
            event_list.extend(dict(case=case,**r) for r in c["rows"])
        plan,meta=layout(t)
        plans.extend(dict(case=case,**r) for r in meta)
        boot_model={}
        base=(errors["persistence"][0]**2).mean(0)
        ens_table={"issue_end_utc":np.datetime_as_string(t+np.timedelta64(1,"h"),unit="h",timezone="UTC")}
        for model,err in errors.items():
            # Same seed order and float32 ensemble averaging as the frozen CUDA code.
            ensemble=(err+y).astype("f4").mean(0).astype("f8")-y
            for h in range(3):
                ens_table[f"{model}_error_h{h+1}"]=ensemble[:,h]
            boot_model[model]=resampled_rmse(ensemble,plan)
            for basis,d in [("ensemble",ensemble),*zip(SEEDS,err)]:
                key=dict(case=case,model=model,seed_basis=str(basis))
                for j in range(3):
                    moments.append(dict(**key,horizon=f"h{j+1}",target_variance=np.var(y[:,j]),
                                        cov_target_error=np.mean((y[:,j]-y[:,j].mean())*(d[:,j]-d[:,j].mean()))))
                for h,values in zip(HORIZONS,metrics(d,y,base)):
                    metrics_rows.append(dict(**key,horizon=h,n=len(ix),**dict(zip(
                        ["rmse_nT","mae_nT","r","skill_mse","skill_rmse","bias_nT"],values))))
                for cal in calendars:
                    for mode in ["pre_1h","pre_upto_3h","pre_3h_exact","risk_3h"]:
                        w,entries=verify(d+y,cal,mode,basis=="ensemble")
                        warning.append(dict(**key,**w))
                        ledger.extend(dict(**key,threshold_nT=cal["threshold"],mode=mode,**r) for r in entries)
        pd.DataFrame(ens_table).to_csv(dest/(case+"_ensemble_errors.csv.gz"),index=False,
                     float_format="%.15g",compression={"method":"gzip","mtime":0,"compresslevel":4})
        stored[case]=boot_model
        for a,b in [(OBS,m) for m in errors if m!=OBS]+[("gnn_signed","gnn_absolute")]:
            kind="primary" if (a,b)==(OBS,"gnn_identity") else ("mechanism" if a=="gnn_signed" else "other")
            boot.extend(contrast(boot_model[a],boot_model[b],kind=kind,case_a=case,model_a=a,case_b=case,model_b=b))
    for m in manifest["model_order"]:
        boot.extend(contrast(stored["masked_2324"][m],stored["full_2324"][m],kind="mask_minus_full",
                     case_a="masked_2324",model_a=m,case_b="full_2324",model_b=m))
    for rows,name in [(metrics_rows,"metrics"),(moments,"moments"),(warning,"warning_summary"),(ledger,"warning_ledger"),
             (event_list,"first_crossings"),(coverage,"coverage"),(boot,"bootstrap"),(plans,"block_segments")]:
        save(rows,dest/(name+".csv"))
    ms=pd.DataFrame(metrics_rows)
    ms=ms[(ms.seed_basis=="ensemble")&(ms.horizon=="mean3")]
    print(ms.pivot(index="model",columns="case",values="rmse_nT").to_string())
    subset=ms.pivot(index="model",columns="case",values="rmse_nT")
    subset["mask_minus_full"]=subset.masked_2324-subset.full_2324
    subset["year_2025_minus_masked_descriptive"]=subset.year_2025-subset.masked_2324
    save(subset.reset_index(),dest/"overview.csv")
    print("ALL TABLES COMPLETE")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path("work/received"))
    ap.add_argument("--dest",type=Path,default=Path("outputs/tables"))
    args=ap.parse_args()
    run(args.results,args.dest)
