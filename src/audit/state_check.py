#!/usr/bin/env python3
"""Independent read-only checks of the state and state2 decomposition tables."""
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd

from common_alerts import (ROOT, GRAPHS, REG, DYN, ID, SEEDS, IX, need, same,
                           regular, block_plan, reduce_blocks, dispatch, match)


def read(branch, name, keys):
    return pd.read_csv(ROOT/branch/(name+".csv")).set_index(keys.split(), verify_integrity=True).sort_index()


def check_manifest(branch):
    d = ROOT/branch
    info = json.loads((d/"manifest.json").read_bytes())
    same([info[k] for k in ("seed","draws","block_hours")], [20261223,5000,168], "plan")
    for name, sha in info["sha256"].items():
        p = (d/name).resolve()
        need(ROOT in p.parents and hashlib.sha256(p.read_bytes()).hexdigest()==sha, "manifest "+name)


def opportunities(ix, ready, events):
    # Enumerate backwards from each event rather than scanning future labels.
    loc = {int(t):r for r,t in enumerate(ix) if ready[r]}
    channels = np.zeros((len(ix),3), bool)
    hist = Counter()
    for e in events:
        leads = []
        for h in (1,2,3):
            if e-h in loc:
                channels[loc[e-h],h-1] = True
                leads.append(str(h))
        hist["|".join(leads)] += 1
    c = channels.any(axis=1)
    need(channels.sum()==c.sum() and "" not in hist, "one target per origin")
    masks = {"A":~ready,"B":ready & ~c,"C":c,"all":np.ones(len(ix),bool)}
    need(np.all(sum(masks[k] for k in "ABC")==1), "partition")
    layers = {k:np.broadcast_to(row[:,None],channels.shape) for k,row in masks.items()}
    for k,lead in (("H1",[0]),("H2",[1]),("H3",[2]),("H23",[1,2])):
        layers[k] = channels & np.isin(np.arange(3),lead)
    return layers,hist


def polar(task):
    grid = np.arange("2006-01-01","2009-01-01",dtype="datetime64[h]")
    ix = np.arange(59,len(grid)-3)
    with np.load(ROOT/"polar/outputs"/(task+"_evidence.npz"),allow_pickle=False) as z:
        same(z["indices"],ix,"polar indices")
        same(z["t_start"],grid[ix],"polar clock")
        same(z["seeds"],SEEDS,"polar seeds")
        models, ready, events = list(z["models"]), z["ready"], z["events"]
        need(len(events)==(181 if task=="ae" else 28) and (np.diff(events)>24).all(), "polar events")
        err, signal = z["errors"].mean(axis=1), z["signals"][:,-1]
        codes = (ID,"gnn_static_qd",GRAPHS[2],DYN)
        early = []
        for model in (DYN,ID):
            issued = dispatch(ix,signal[models.index(model)].any(axis=1),ready)
            early.append({e for t,e in match(issued,events).items() if e-t>=2})
        a,b = early
        r = read("state","early_overlap","target").loc[task]
        same(r, [len(events),len(events),len(a),len(b),len(a&b),len(a-b),len(b-a),
                 len(events)-len(a|b)], "paired early overlap")
    return ix, ready, events, codes, err[[models.index(k) for k in codes]]


def compare(r, keys, expected, what):
    same(r[keys.split()].to_numpy(float),expected,what,2e-8)


def verify(exp, ix, ready, events, codes, err):
    branch = "state2" if exp=="wdc_dst" else "state"
    task = exp.split("_")[1]
    masks,hist = opportunities(ix, ready, events)
    if branch=="state":
        opportunities_table = read(branch,"opportunities","target possible_end_leads").loc[task]
        need(set(hist)==set(opportunities_table.index), "opportunity categories")
        for k,n in hist.items():
            same(opportunities_table.loc[k], [n,n*len(k.split("|"))], "opportunity sizes")
    plan = block_plan(ix)
    need(plan[1].shape==(5000,105 if branch=="state2" else 157),"calendar")
    rms = read(branch,"rmse","target layer model").loc[task]
    diffs = read(branch,"contrasts","target layer control").loc[task]
    bias = read("state2","bias","experiment target layer").loc[(exp,task)]
    same([len(rms),len(diffs),len(bias)],[32,24,4],"complete tables")
    p = np.transpose(err,(1,2,0))
    need(np.isfinite(p).all() and p.shape==(len(ix),3,4), "residuals")
    gains = {}
    for layer, mask in masks.items():
        aligned = layer.startswith("H")
        used = mask.any(axis=1)
        meta = [used.sum(), mask.sum(), *mask.sum(axis=0), len(np.unique(plan[0][used]))]
        selected = p[mask]
        pooled = np.sqrt(np.mean(selected**2, axis=0))
        by_h = np.array([np.sqrt(np.mean(p[m,h]**2,axis=0)) if m.any() else np.full(4,np.nan)
                         for h,m in enumerate(mask.T)])
        point = pooled if aligned else by_h.mean(axis=0)
        for i,k in enumerate(codes):
            r = rms.loc[(layer,k)]
            same(r.iloc[:6].to_numpy(int),meta,"sample counts")
            need(r.rmse_rule==("aligned" if aligned else "mean3"), "pool rule")
            compare(r,"rmse pooled_rmse rmse_h1 rmse_h2 rmse_h3",[point[i],pooled[i],*by_h[:,i]], "rmse")
        # Draw on the full axis. Empty cells carry zero counts and zero sums.
        squares = (p**2)*mask[:,:,None]
        numerator = reduce_blocks(plan,squares)
        denominator = reduce_blocks(plan,mask.astype(float))
        need((denominator.sum(axis=1)>0).all(), "empty resample")
        if aligned:
            draw = np.sqrt(numerator.sum(axis=1)/denominator.sum(axis=1)[:,None])
        else:
            draw = np.sqrt(numerator/denominator[:,:,None]).mean(axis=1)
        total = squares.sum(axis=(0,1))
        gains[layer] = (total[:-1]-total[-1])/(3*len(ix))
        for i,k in enumerate(codes[:-1]):
            row = diffs.loc[(layer,k)]
            same(row.iloc[:6].to_numpy(int),meta,"contrast counts")
            delta = draw[:,-1]-draw[:,i]
            g = (numerator[:,:,i]-numerator[:,:,-1]).sum(axis=1)/(3*plan[2])
            compare(row,"dynamic_rmse control_rmse delta_rmse delta_lo delta_hi delta_valid G G_lo G_hi G_valid",
                    [point[-1],point[i],point[-1]-point[i],*np.quantile(delta,[.025,.975]),5000,
                     gains[layer][i],*np.quantile(g,[.025,.975]),5000],"paired intervals")
        if aligned:
            row = bias.loc[layer]
            same(row.iloc[:6].to_numpy(int),meta,"bias counts")
            v = selected[:,[0,-1]]
            me = v.mean(axis=0)
            var = v.var(axis=0,ddof=0)
            mse = (v**2).mean(axis=0)
            same(me**2+var,mse,"MSE identity",2e-8)
            for name,value in (("me",me),("me2",me**2),("variance",var),("mse",mse)):
                compare(row," ".join(k+"_"+name for k in ("identity","dynamic","delta")),
                        [*value,value[1]-value[0]], "signed biases")
            if layer=="H23":
                change = ((p[:,:,-1]-p[:,:,0])*mask).sum(axis=1)
                boot = reduce_blocks(plan,change)/denominator.sum(axis=1)
                compare(row,"delta_me_lo delta_me_hi delta_me_valid",[*np.quantile(boot,[.025,.975]),5000],"ME interval")
                print("PASS",exp,"origins A/B/C",*(int(masks[k][:,0].sum()) for k in "ABC"),
                      "H23 n",len(v),"ME delta nT",round(me[1]-me[0],6),"95%",np.quantile(boot,[.025,.975]))
            else:
                need(row[["delta_me_lo","delta_me_hi","delta_me_valid"]].isna().all(),"unplanned CI")
    same(sum(gains[k] for k in "ABC"),gains["all"],"additive G",1e-8)


if __name__=="__main__":
    for name in ("state","state2"):
        check_manifest(name)
    for task in ("ae","dst"):
        verify("polar_"+task,*polar(task))
    _, y, ready, events, x = regular()
    verify("wdc_dst",IX,ready[0],events[0],GRAPHS,x[[REG.index(k) for k in GRAPHS],-1]-y)
    print("PASS state, state2 manifests, 96 RMSE, 72 paired contrasts, 12 bias rows and polar overlaps")
