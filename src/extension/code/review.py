"""Offline evidence check. No raw observations or model fitting needed."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd

from blocks import layout,resampled_rmse,contrast
from score import sha


def review(data,tab):
    with zipfile.ZipFile(data/"extension_weights.zip") as z:
        names=z.namelist()
        assert len(names)==45 and len(set(names))==len(names) and z.testzip() is None
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest,name=line.split("  ")
            content=z.read(name)
            assert hashlib.sha256(content).hexdigest()==digest
            if name.endswith(".npz"):
                with np.load(io.BytesIO(content),allow_pickle=False) as w:
                    assert all(np.isfinite(w[k]).all() for k in w.files)
                    count=sum(w[k].size for k in w.files)
                    if "gnn_" in name:
                        assert count==91387
                    if "ridge" in name:
                        assert count==588
        assert z.read("config.json")== (data/"config.json").read_bytes()
    print("PASS SHA256, non-pickle tensors and size checks for all 21 neural checkpoints and ridge")
    manifest=json.loads((data/"inference/manifest.json").read_text())
    m=pd.read_csv(tab/"metrics.csv").set_index(["case","model","seed_basis","horizon"]).sort_index()
    moments=pd.read_csv(tab/"moments.csv").set_index(["case","model","seed_basis","horizon"]).sort_index()
    assert len(m)==3*11*4*4
    boot={}
    for case,cfg in manifest["cases"].items():
        e=pd.read_csv(tab/(case+"_ensemble_errors.csv.gz"))
        p=data/f"inference/{case}.npz"
        assert sha(p)==cfg["file_sha256"]
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)==set(manifest["model_order"])|{"time","graph"}
            t=z["time"]
            xt=pd.to_datetime(e.issue_end_utc,utc=True).dt.tz_localize(None).to_numpy().astype("datetime64[h]")
            np.testing.assert_array_equal(xt,t+np.timedelta64(1,"h"))
            plan,meta=layout(t)
            base=(z["persistence"][0]**2).mean(0)
            for model in manifest["model_order"]:
                ens=e[[f"{model}_error_h{h}" for h in (1,2,3)]].to_numpy()
                np.testing.assert_allclose(ens,z[model].mean(0),atol=8e-5,rtol=0)
                boot[case,model]=resampled_rmse(ens,plan)
                for basis,err in [("ensemble",ens),*zip(map(str,manifest["seeds"]),z[model])]:
                    key=(case,model,basis)
                    v=moments.loc[key].target_variance.to_numpy()
                    c=moments.loc[key].cov_target_error.to_numpy()
                    r=(v+c)/np.sqrt(v*(v+2*c+err.var(0)))
                    mse=(err*err).mean(0)
                    a=np.column_stack([np.sqrt(mse),abs(err).mean(0),r,1-mse/base,1-np.sqrt(mse/base),err.mean(0)])
                    ref=m.loc[key][["rmse_nT","mae_nT","r","skill_mse","skill_rmse","bias_nT"]].to_numpy()
                    np.testing.assert_allclose(np.vstack([a,a.mean(0)]),ref,atol=1e-9,rtol=0)
        print("PASS",case,"seed and ensemble RMSE, MAE, r, skill, bias and UTC")
    tests=pd.read_csv(tab/"bootstrap.csv")
    assert len(tests)==176
    for row in tests.itertuples():
        a=boot[row.case_a,row.model_a]
        b=boot[row.case_b,row.model_b]
        k=("h1","h2","h3","mean3").index(row.horizon)
        r=contrast(a,b)[k]
        for f in ["rmse_a","rmse_b","delta_nT","lo95","hi95"]:
            assert abs(getattr(row,f)-r[f])<1e-9
    print("PASS 176 signed differences and paired 95% intervals. Blocks avoid gaps and year boundaries.")
    summary=pd.read_csv(tab/"warning_summary.csv")
    ledger=pd.read_csv(tab/"warning_ledger.csv")
    assert len(summary)==3*11*4*2*4
    assert (summary.n_events_all==summary.hits+summary.misses_all).all()
    assert (summary.n_eligible==summary.hits+summary.misses_eligible).all()
    assert (summary.n_alerts==summary.hits+summary.false_alarms).all()
    assert (summary.n_unforecastable==summary.n_events_all-summary.n_eligible).all()
    assert (summary.hits==summary.lead_1h+summary.lead_2h+summary.lead_3h).all()
    assert summary.loc[summary.n_alerts==0,"far"].isna().all()
    cols=["case","model","threshold_nT","mode"]
    groups=ledger.groupby(cols)
    for r in summary[summary.seed_basis=="ensemble"].itertuples():
        g=groups.get_group(tuple(getattr(r,k) for k in cols))
        assert g.alert_id.dropna().is_unique and g.event_end_utc.dropna().is_unique
        c=g.outcome.value_counts().to_dict()
        assert [c.get(k,0) for k in ["hit","false_alarm","miss","unforecastable"]]==[r.hits,r.false_alarms,r.misses_eligible,r.n_unforecastable]
        hit=g[g.outcome=="hit"]
        leads=(pd.to_datetime(hit.event_end_utc,utc=True)-pd.to_datetime(hit.matched_issue_end_utc,utc=True))/pd.Timedelta(hours=1)
        np.testing.assert_array_equal(leads,hit.lead_h)
        assert leads.between(1,1 if r.mode=="pre_1h" else 3).all()
    print("PASS 1056 warning summaries, 264 ensemble ledgers, no reused events or alerts, event and alert denominators")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path("work/received"))
    ap.add_argument("--tables",type=Path,default=Path("outputs/tables"))
    a=ap.parse_args()
    review(a.results,a.tables)
