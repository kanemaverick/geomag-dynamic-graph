#!/usr/bin/env python3
"""Independent paired readout replay. No model evaluation or raw station samples."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT/"readout"
ARMS = ("event","quiet","risk")
REGIONS = ("auroral_65_75","auroral_nightside","nightside_18_06")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def run():
    src = json.loads((D/"audit.json").read_bytes())["source_sha256"]
    for key,sha in src.items():
        if key.startswith("evidence/"):
            f = (ROOT/key[9:]).resolve()
            need(ROOT in f.parents and hashlib.sha256(f.read_bytes()).hexdigest()==sha, "source "+key)
    qc = json.loads((ROOT/"model/logs/provenance.json").read_bytes())["local_qc_file"]
    need(src["study/data/hourly_qc.npz"]==qc, "input fingerprint")
    anchor = {}
    for arm,suffix in [("quiet",""),("risk","_at_risk")]:
        rows = pd.read_csv(ROOT/"physics"/("controls"+suffix+"_dst50_nonoverlap.csv"))
        need(len(rows)==rows.event_id.nunique()==49 and rows.matched.all(),"controls")
        for r in rows.itertuples():
            e = pd.Timestamp(r.event_time_start_utc)
            need(anchor.setdefault((r.event_id,"event"),e)==e,"event alignment")
            anchor[r.event_id,arm] = pd.Timestamp(r.control_time_start_utc)
    df = pd.read_csv(D/"readout.csv.gz",float_precision="round_trip")
    need(len(df)==19992 and df.hour_start_utc.nunique()==294,"hours")
    counts = pd.read_csv(D/"station_counts.csv").set_index(["event_id","lead_h"],verify_integrity=True)
    gpu = pd.read_csv(ROOT/"model/interpretation/event_pre12h_group_attention.csv").set_index(
                        ["event_id","lead_h","group"],verify_integrity=True)
    valid_counts = []
    values = {}
    for (event,lead),block in df.groupby(["event_id","lead_h"]):
        data = {arm:g.sort_values("station") for arm,g in block.groupby("arm")}
        masks = {}
        for arm in ARMS:
            g = data[arm]
            need(list(g.station)==list(range(1,69)) and g.anchor_start_utc.nunique()==g.hour_start_utc.nunique()==1,
                 "anonymous station keys")
            a = anchor[event,arm]
            need(pd.Timestamp(g.anchor_start_utc.iloc[0],tz="UTC")==a and
                 pd.Timestamp(g.hour_start_utc.iloc[0],tz="UTC")+pd.Timedelta(hours=int(lead))==a,"UTC")
            masks[arm] = g.valid.to_numpy(bool)
            need(abs(g.weight.sum()-1)<3e-7 and g.weight[g.valid==0].eq(0).all(), "normalization")
        v,q,r = (masks[k] for k in ARMS)
        common = v&q&r
        sizes = [int(m.sum()) for m in (v,q,r,v&q,v&r,r&q,common)]
        np.testing.assert_array_equal(counts.loc[event,lead].to_numpy(),[1,*sizes])
        valid_counts.append(sizes)
        for arm,g in data.items():
            aur,night = g.auroral.to_numpy(bool),g.night.to_numpy(bool)
            w = g.weight.to_numpy(float)
            for region,area in zip(REGIONS,(aur,aur&night,night)):
                for basis,mask in [("available",masks[arm]),("common",common)]:
                    frozen = w[mask&area].sum()
                    share = frozen/w[mask].sum() if basis=="common" else frozen
                    pp = 100*(share-area[mask].mean())
                    values.setdefault((region,basis,event,arm),[]).append(pp)
                    if basis=="available" and arm!="risk":
                        row = gpu.loc[event,lead,region]
                        prefix = "storm" if arm=="event" else "ctrl"
                        need(row[prefix+"_n_valid_group"]==sum(area&mask) and
                             row[prefix+"_n_valid_total"]==sum(mask),"GPU sector counts")
                        need(abs(row[prefix+"_excess"]*100-pp)<0.00534,"CPU/GPU attention")
    avail = pd.read_csv(D/"availability.csv").set_index("station_set",verify_integrity=True)
    need(len(valid_counts)==len(counts)==98 and len(avail)==7,"availability coverage")
    for name,n in zip(("event","quiet","risk","event_and_quiet","event_and_risk","risk_and_quiet","common"),
                      np.array(valid_counts).T):
        np.testing.assert_allclose(avail.loc[name].to_numpy(),
            [98,n.mean(),*np.quantile(n,[0,.25,.5,.75,1]),sum(n==0)],rtol=0,atol=1e-12)
    ids = sorted(df.event_id.unique())
    need(len(ids)==49 and all(len(z)==2 for z in values.values()),"two leads per event")
    # Independent float64 reduction. The available-station archive uses float32.
    draws = np.random.default_rng(20261223).choice(49,size=(5000,49),replace=True)
    weights = np.array([np.bincount(row,minlength=49) for row in draws])
    effects = pd.read_csv(D/"effect.csv").set_index(["region","basis","contrast"],verify_integrity=True)
    need(len(effects)==18,"effect coverage")
    peak = {"available":0.0,"common":0.0}
    for region in REGIONS:
        for basis in peak:
            for l,r in (("event","quiet"),("event","risk"),("risk","quiet")):
                key = region,basis,l+"_minus_"+r
                delta = np.array([np.mean(values[region,basis,i,l])-np.mean(values[region,basis,i,r]) for i in ids])
                boots = np.einsum("ij,j->i",weights,delta,optimize=False)/49
                estimate = [delta.mean(),*np.quantile(boots,[.025,.975])]
                ref = effects.loc[key]
                need(ref.unit=="percentage_points" and ref.n_events==49,"units")
                gap = max(abs(np.array(estimate)-ref[["estimate_pp","ci95_lo_pp","ci95_hi_pp"]].to_numpy(float)))
                peak[basis] = max(peak[basis],float(gap))
                if region==REGIONS[0] and l=="event":
                    print("PASS",basis,key[-1],"pp",np.round(estimate,6))
    need(peak["available"]<1e-5 and peak["common"]<1e-10,"effect deviation")
    print("PASS 294 times aligned to 49 physics pairs, 98 station intersections, 7 availability and",
          "18 effect rows. Max float64 gaps (pp)",peak)


if __name__=="__main__":
    run()
