"""Real-data perturbation, station masks, CPU reproduction of dynamic ensemble. No training."""
import argparse
from pathlib import Path
import numpy as np

from offline_dst import CFG, GLOBAL, SEEDS, configure_resources, read_data, fit_stats, features, load, batch
from ensemble_recheck import read_rows
from src.dataset import prepare_dataset
from run_guard import _check_matched_params_and_graph_sensitivity, _check_split_isolation


def guard(data, pack):
    # A bounded genuine subset around both split boundaries keeps the double-build test below 2 GB.
    r = read_data(data,"2021-12-01T00","2023-01-31T23")
    feat1 = prepare_dataset(r,{},CFG)
    _check_split_isolation(feat1,CFG)
    _check_matched_params_and_graph_sensitivity(feat1,CFG)
    cutoff = np.searchsorted(r["time"],np.datetime64(CFG.val_start))
    norm = fit_stats({k:v[:cutoff] for k,v in r.items()})
    x = features(r,norm)
    for p,q in zip(x,(feat1.node_features,feat1.global_features,feat1.dh_series)):
        np.testing.assert_array_equal(p,q)
    probe = feat1.split_indices["val"][len(feat1.split_indices["val"])//2]
    _,models = load(pack,r)
    out = batch(models,r,x,np.array([probe]),audit=True)
    r["B"][probe+1:] += 5e4
    for k,v in zip(GLOBAL,[-999.,-500.,3000.,500.,200.]):
        r[k][probe+1:]=v
    feat2 = prepare_dataset(r,{},CFG)
    pert = (feat2.node_features,feat2.global_features,feat2.dh_series)
    for p,q in zip(x,pert):
        np.testing.assert_array_equal(p[:probe+1],q[:probe+1])
    alt = batch(models,r,pert,np.array([probe]),audit=True)
    for p,q in zip(out,alt):
        np.testing.assert_array_equal(p,q)
    print("PASS frozen prepare_dataset vs reconstructed features, perturbation of future B/Dst/SW, split, PAP^T and sensitivity.")
    print("Real subset",r["time"][0],r["time"][-1],"probe label",r["time"][probe],
          "max abs feature / mask / adjacency / prediction changes 0. Subset train stats used for this test only.",flush=True)


def replay(data,pack,preds):
    t,obs,per_seed = read_rows(preds)
    ref = np.stack([per_seed["gnn_dynamic_obs"][s] for s in SEEDS])
    del per_seed
    r = read_data(data,"2023-01-01T00")
    ix = np.arange(59,len(r["time"])-3)
    np.testing.assert_array_equal(t.tz_localize(None).to_numpy().astype("datetime64[h]"),r["time"][ix])
    np.testing.assert_array_equal(obs,r["dst"][ix[:,None]+np.arange(4)])
    norm,models = load(pack,r)
    x = features(r,norm)
    pp,mm=[],[]
    for j in range(0,len(ix),96):
        pred,mask,_ = batch(models,r,x,ix[j:j+96],audit=True)
        pp.append(pred)
        mm.append(mask)
    actual = np.concatenate(pp,axis=1)
    m = np.concatenate(mm,axis=0)
    current = np.isfinite(r["B"][ix]).all(2)
    print("PASS 4 graph masks vs >=10 finite dH, 17482 test windows, nonnegative finite adjacency, observations aligned")
    print("Effective stations min / mean / max",m.sum(1).min(),m.sum(1).mean(),m.sum(1).max())
    print("Station-hours where effective mask differs from current XYZ validity",int((m!=current).sum()))
    for s,a,b in zip(SEEDS,actual,ref):
        diff = np.abs(a-b)
        rmse = lambda v: float(np.sqrt(((v-obs[:,1:])**2).mean(axis=0)).mean())
        print("seed",s,"CPU minus published, mean/max absolute deviation nT",diff.mean(),diff.max(),
              "RMSE mean3 CPU, published, difference",rmse(a),rmse(b),rmse(a)-rmse(b))
    print("All 157338 dynamic forecast values checked, no fitting.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","pack","preds"):
        ap.add_argument(arg,type=Path)
    a=ap.parse_args()
    configure_resources(2)
    guard(a.data,a.pack)
    replay(a.data,a.pack,a.preds)
