"""Offline, fixed-ensemble WDC strata and signed first-crossing residuals."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import gzip
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"evidence/state2" if HERE.parent.name=="study" else HERE
MODEL = "model/final_test/"
PRED = MODEL+"predictions_test.csv.gz"
COOL = MODEL+"warning_at_risk_3h_cooldown_"
RISK = "risk/predictions_test_2023_2024.csv.gz"
METRICS = "model/recheck/ensemble_metrics.csv"
POLAR = "polar/outputs/{}_evidence.npz"
FROZEN = "state/contrasts.csv"
SOURCES = (PRED, RISK, METRICS, COOL+"ledger.csv", COOL+"summary.csv",
           POLAR.format("ae"), POLAR.format("dst"), FROZEN)
MODELS = ("gnn_identity","gnn_static_geo","gnn_dynamic_perm","gnn_dynamic_obs")
SEEDS = (42,123,456)
GRID = np.arange("2023-01-01T00","2025-01-01T00",dtype="datetime64[h]")
DRAWS, SEED = 5000, 20261223
H = ("H1","H2","H3","H23")


def check(test, why):
    if not test:
        raise ValueError(why)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(131072),b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def source(name):
    return OUT.parent/name


def csv_bytes(rows):
    sink = io.StringIO()
    w = csv.DictWriter(sink, list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return sink.getvalue().encode("utf-8")


def block_draws(blocks):
    ids = np.random.default_rng(SEED).integers(0,blocks,size=(DRAWS,blocks))
    fingerprint = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
    if blocks==157:
        check(fingerprint=="fb21e9f6a561e302d46a360343e77f0530b99b484a95ebfd73a1f39e2c7f12ec",
              "polar draws differ from state")
    weights = np.empty((DRAWS+1,blocks))
    weights[0] = 1
    for i,row in enumerate(ids,1):
        weights[i] = np.bincount(row,minlength=blocks)
    return weights,fingerprint


def groups(ix,ready,events):
    """First layer uses whole issue rows. The second uses only individual event targets."""
    target = ready[:,None] & np.isin(ix[:,None]+[1,2,3],events)
    c = target.any(axis=1)
    check((target.sum(axis=1)<=1).all(), "multiple first crossings in one forecast window")
    rows = {"A":~ready,"B":ready & ~c,"C":c,"all":np.ones(len(ix),dtype=bool)}
    masks = {s:np.repeat(m[:,None],3,axis=1) for s,m in rows.items()}
    for h in range(3):
        masks["H"+str(h+1)] = target & (np.arange(3)==h)
    masks["H23"] = masks["H2"] | masks["H3"]
    check(np.all(sum(masks[s] for s in "ABC")==1) and target.sum()==c.sum(),"partition")
    return masks


def history(dst):
    """Use t-23 through t only. Earlier history is unavailable for the first 23 rows."""
    quiet = np.isfinite(dst) & (dst > -50)
    ready = np.convolve(quiet,np.ones(24,dtype=int),"full")[:len(dst)]==24
    events = np.flatnonzero(ready[:-1] & (dst[1:]<=-50))+1
    return ready,events


def wdc():
    # Time stamps refer to hour starts. Validation uses observation labels, never risk predictions.
    stamps = {str(t)+":00:00Z":i for i,t in enumerate(GRID)}
    dst = np.full(len(GRID),np.nan)
    flags = np.zeros((len(GRID),3),int)
    with gzip.open(source(RISK),"rt",encoding="utf-8",newline="") as f:
        for i,r in enumerate(csv.DictReader(f)):
            check(stamps[r["time_start_utc"]]==i and r["quiet_24h_eligible"] in ("True","False"),
                  "risk grid/flag")
            dst[i] = float(r["dst_t"])
            flags[i] = (r["quiet_24h_eligible"]=="True",int(r["y_3h_cross50"]),
                        int(r["label_lead_to_end_h"]))
    check(np.isfinite(dst).all(),"WDC history incomplete")
    ready,events = history(dst)
    check(len(events)==50 and (np.diff(events)>24).all(),"WDC first crossings")
    # Keep actual prediction origins. Reject duplicates and verify each of 12 ordered streams.
    ix = np.arange(59,len(GRID)-3)
    check(len(ix)==17482,"WDC evaluation window")
    pred = np.full((len(ix),3,len(MODELS),3),np.nan)
    count = np.zeros((len(MODELS),3),int)
    obs = [tuple(dst[i:i+4]) for i in ix]
    with gzip.open(source(PRED),"rt",encoding="utf-8",newline="") as f:
        rows = csv.reader(f)
        check(next(rows)=="time_utc obs_t obs_h1 obs_h2 obs_h3 model seed pred_h1 pred_h2 pred_h3".split(),
              "prediction columns")
        for r in rows:
            if r[5] not in MODELS:
                continue
            m,s = MODELS.index(r[5]),SEEDS.index(int(r[6]))
            k = count[m,s]
            check(stamps[r[0]]==ix[k] and tuple(map(float,r[1:5]))==obs[k],"issue/target alignment")
            pred[k,:,m,s] = r[7:10]
            count[m,s] += 1
    check((count==len(ix)).all() and np.isfinite(pred).all(),"incomplete WDC predictions")
    errors = pred.mean(axis=3)-np.asarray(obs)[:,1:,None]
    masks = groups(ix,ready[ix],events)
    leads = sum(h*masks["H"+str(h)].any(axis=1) for h in (1,2,3))
    expected = np.column_stack([ready[ix],np.where(ready[ix],leads>0,-1),np.where(leads,leads,-1)])
    check(np.array_equal(expected,flags[ix]),"ready, event or lead mismatch vs risk labels")
    check(ready[ix].sum()==15070 and np.array_equal(ix[masks["H1"][:,0]]+1,events),"opportunities")
    for h in (1,2,3):
        missing = np.setdiff1d(events,ix[masks["H"+str(h)][:,h-1]]+h)
        check(list(map(str,GRID[missing]))==(["2024-10-10T17"] if h==3 else []),"event opportunity")
        check(not ready[missing-h].any(),"missing eligible event")
    for model in MODELS:
        summary, = [r for r in read(source(COOL+"summary.csv")) if r["model"]==model
                    and float(r["threshold_nT"])==-50 and r["seed_basis"]=="ensemble_mean_[42, 123, 456]"]
        check(int(summary["n_at_risk_hours"])==ready[ix].sum() and int(summary["n_events"])==len(events)
              and summary["protocol"]=="at_risk_24h_quiet_fixed_3h_cooldown_strict_1to1","cooldown basis")
        ledger = [r["event_time_utc"] for r in read(source(COOL+"ledger.csv"))
                  if r["model"]==model and float(r["threshold_nT"])==-50 and r["event_time_utc"]]
        check(sorted(ledger)==list(map(str,GRID[events])),"cooldown event mismatch")
    ref = {(r["model"],r["horizon"]):r for r in read(source(METRICS))}
    rmse = np.sqrt((errors**2).mean(axis=0))
    for m,model in enumerate(MODELS):
        for key,value in zip(("h1","h2","h3","mean3"),[*rmse[:,m],rmse[:,m].mean()]):
            r = ref[model,key]
            check(int(r["n"])==len(ix) and abs(value-float(r["rmse_nT"]))<1e-8,"WDC ensemble mismatch")
    print("PASS WDC: 12 streams, 17482 origins, 15070 ready, 50 events, risk labels and cooldown ledgers")
    return ix,masks,errors


def polar(target):
    grid = np.arange("2006-01-01T00","2009-01-01T00",dtype="datetime64[h]")
    with np.load(source(POLAR.format(target)),allow_pickle=False) as z:
        ix = z["indices"]
        check(np.array_equal(ix,np.arange(59,len(grid)-3)) and np.array_equal(z["t_start"],grid[ix])
              and np.array_equal(z["seeds"],SEEDS) and z["ready"].dtype==bool,"polar time/seeds")
        models = z["models"].tolist()
        pair = [models.index(MODELS[j]) for j in (0,-1)]
        masks = groups(ix,z["ready"],z["events"])
        # Shared observation across seeds. Average signed errors before taking any powers.
        e = z["errors"][pair].mean(axis=1).transpose(1,2,0)
        check(e.shape==(26242,3,2) and np.isfinite(e).all(),"polar residuals")
    return ix,masks,e


def summaries(values):
    selected = np.isfinite(values[1:])
    ok = int(selected.sum())
    lo,hi = (np.percentile(values[1:][selected],[2.5,97.5],method="linear")
             if ok else (None,None))
    return values[0],lo,hi,ok


def calculate(loss,mask,block,weights,full_n,mode):
    """One issue block per row. Add losses, then apply square root to each horizon."""
    counts = np.zeros((weights.shape[1],3))
    sums = np.zeros((weights.shape[1],3,len(MODELS)))
    np.add.at(counts,block,mask)
    np.add.at(sums,block,loss*mask[:,:,None])
    n = np.einsum("ib,bh->ih",weights,counts)
    ss = np.einsum("ib,bhm->ihm",weights,sums)
    channels = n.sum(1)
    total = ss.sum(1)
    g = (total[:,:-1]-total[:,[-1]])/(3*full_n[:,None])
    pooled = np.sqrt(total/np.maximum(channels[:,None],1))
    pooled[channels==0] = np.nan
    horizons = np.sqrt(ss/np.maximum(n[:,:,None],1))
    horizons[n==0] = np.nan
    rmse = horizons.mean(1) if mode=="mean3" else pooled
    return n,rmse,pooled,g,horizons


def counts(target,layer,mask,block):
    n = mask.sum(0)
    return dict(target=target,layer=layer,n_origins=int(mask.any(1).sum()),n_channels=int(mask.sum()),
                n_h1=int(n[0]),n_h2=int(n[1]),n_h3=int(n[2]),blocks=len(np.unique(block[mask.any(1)])))


def contrasts(ix,masks,errors,weights,outputs):
    loss = errors**2
    block = ix//168
    sizes = np.bincount(block)
    check(len(sizes)==105 and sizes[0]==109 and sizes[-1]==69 and (sizes[1:-1]==168).all(),
          "uncompressed calendar")
    full_n = np.einsum("ib,b->i",weights,sizes)
    gains = {}
    for layer,mask in masks.items():
        mode = "aligned" if layer in H else "mean3"
        n,rmse,pooled,g,horizons = calculate(loss,mask,block,weights,full_n,mode)
        gains[layer] = g
        valid = n.sum(axis=1)>0
        info = counts("dst",layer,mask,block)
        for j,m in enumerate(MODELS):
            outputs["rmse"].append(dict(**info,model=m,rmse_rule=mode,rmse=rmse[0,j],
                pooled_rmse=pooled[0,j],**{"rmse_h"+str(h+1):horizons[0,h,j] if n[0,h] else None for h in range(3)}))
        for j,m in enumerate(MODELS[:-1]):
            d,dl,dh,dn = summaries(rmse[:,-1]-rmse[:,j])
            gain,gl,gh,gn = summaries(np.where(valid,g[:,j],np.nan))
            outputs["contrasts"].append(dict(**info,control=m,rmse_rule=mode,dynamic_rmse=rmse[0,-1],
                control_rmse=rmse[0,j],delta_rmse=d,delta_lo=dl,delta_hi=dh,delta_valid=dn,
                G=gain,G_lo=gl,G_hi=gh,G_valid=gn))
    add_err = np.max(np.abs(gains["A"]+gains["B"]+gains["C"]-gains["all"]))
    check(add_err<1e-9 and np.allclose(gains["H2"]+gains["H3"],gains["H23"],atol=1e-10,rtol=0),
          "gain additivity")
    print("PASS WDC: G closure all draws, max absolute error",add_err)


def paired_me(diff,blocks,weights):
    n = np.bincount(blocks,minlength=weights.shape[1])
    total = np.bincount(blocks,weights=diff,minlength=weights.shape[1])
    den = np.einsum("ib,b->i",weights,n)
    num = np.einsum("ib,b->i",weights,total)
    return summaries(np.divide(num,den,out=np.full_like(num,np.nan),where=den>0))


def moments(e):
    """Columns are identity and dynamic. Population variance uses divisor n."""
    me = e.mean(0)
    squared = me**2
    var = e.var(0,ddof=0)
    mse = (e**2).mean(0)
    check(np.allclose(squared+var,mse,rtol=1e-12,atol=1e-9),"residual identity")
    result = {}
    for k,x in [("me",me),("me2",squared),("variance",var),("mse",mse)]:
        result["identity_"+k],result["dynamic_"+k] = x
        result["delta_"+k] = x[1]-x[0]
    check(abs(result["delta_mse"]-result["delta_me2"]-result["delta_variance"])<1e-8,"delta MSE closure")
    return result


def biases(experiment,ix,masks,errors,weights,refs,outputs):
    target = experiment.split("_")[1]
    block = ix//168
    for layer in H:
        mask = masks[layer]
        info = counts(target,layer,mask,block)
        e = errors[mask]
        m = moments(e)
        ref, = [r for r in refs if r["control"]==MODELS[0] and r["target"]==target and r["layer"]==layer]
        check(all(str(v)==str(ref[k]) for k,v in info.items()),"stratum mismatch")
        check(abs(np.sqrt(m["identity_mse"])-float(ref["control_rmse"]))<1e-9 and
              abs(np.sqrt(m["dynamic_mse"])-float(ref["dynamic_rmse"]))<1e-9 and
              abs(m["delta_mse"]*len(e)/(3*len(ix))+float(ref["G"]))<1e-9,"MSE/RMSE/G mismatch")
        lo = hi = ok = None
        if layer=="H23":
            d,lo,hi,ok = paired_me(e[:,1]-e[:,0],block[np.nonzero(mask)[0]],weights)
            check(abs(d-m["delta_me"])<1e-9,"paired ME")
            print(experiment,"H23:",len(e),"delta_ME",d,"CI",lo,hi,"valid",ok)
        outputs["bias"].append(dict(experiment=experiment,**info,**m,delta_me_lo=lo,delta_me_hi=hi,
                                    delta_me_valid=ok))


def compute():
    outputs = {k:[] for k in ("rmse","contrasts","bias")}
    weights,wdc_hash = block_draws(105)
    ix,masks,e = wdc()
    contrasts(ix,masks,e,weights,outputs)
    biases("wdc_dst",ix,masks,e[:,:,[0,-1]],weights,outputs["contrasts"],outputs)
    del weights,e
    weights,polar_hash = block_draws(157)
    frozen = list(read(source(FROZEN)))
    check(list(outputs["contrasts"][0])==list(frozen[0]),"frozen contrast schema")
    for target in ("dst","ae"):
        biases("polar_"+target,*polar(target),weights,frozen,outputs)
    check([len(r) for r in outputs.values()]==[32,24,12],"row counts")
    print("PASS H strata, signed MSE identities and RMSE/G checks for all 12 cells")
    return outputs,{"105":wdc_hash,"157":polar_hash}


def verify_rows(expected,actual):
    check(len(expected)==len(actual),"row count")
    for a,b in zip(expected,actual):
        check(list(a)==list(b) and all(b[k]==("" if v is None else str(v))
              or (isinstance(v,(float,np.floating)) and np.isclose(float(b[k]),v,rtol=1e-10,atol=1e-9))
              for k,v in a.items()),"table mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="write tables and manifest; default checks only")
    args = parser.parse_args()
    outputs,draws = compute()
    hashes = {"../"+f:digest(source(f)) for f in SOURCES}
    code = ["state2.py","test_state2.py","README.md"]
    settings = dict(block_hours=168,seed=SEED,draws=DRAWS,draws_sha256=draws)
    if args.write:
        OUT.mkdir(exist_ok=True,parents=True)
        for k,rows in outputs.items():
            (OUT/(k+".csv")).write_bytes(csv_bytes(rows))
        if OUT!=HERE:
            for name in code:
                shutil.copyfile(HERE/name,OUT/name)
    for name in [k+".csv" for k in outputs]+code:
        hashes[name] = digest(OUT/name)
    manifest = OUT/"manifest.json"
    if args.write:
        data = dict(python=sys.version.split()[0],numpy=np.__version__,**settings,sha256=hashes)
        manifest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
        print("PASS wrote three aggregate tables and relative SHA-256 manifest")
    else:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        check(data["sha256"]==hashes and all(data[k]==v for k,v in settings.items()),"manifest mismatch")
        for k,rows in outputs.items():
            verify_rows(rows,list(read(OUT/(k+".csv"))))
        print("PASS read-only reconstruction, relative hashes and all tables")


if __name__=="__main__":
    main()
