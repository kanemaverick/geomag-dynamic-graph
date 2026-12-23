"""Read-only frozen forecast ranking. Only the study copy can publish an evidence folder."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"evidence/opportunity" if HERE.parent.name=="study" else HERE
ROOT = OUT.parent
M = "model/final_test/"
PRED = M+"predictions_test.csv.gz"
SUMMARY = M+"warning_at_risk_3h_cooldown_summary.csv"
LEDGER = M+"warning_at_risk_3h_cooldown_ledger.csv"
REF = "model/recheck/ensemble_metrics.csv"
HISTORY = "risk/predictions_test_2023_2024.csv.gz"
MODELS = ("persistence","obrien_mcpherron_2000","ridge_dst_sw","mlp_dst_sw","nograph_station_gru",
          "gnn_identity","gnn_static_geo","gnn_dynamic_perm","gnn_dynamic_obs")
DYNAMIC = MODELS[-1]
SEEDS = (42,123,456)
GRID = np.arange("2023-01-01T00","2025-01-01T00",dtype="datetime64[h]")
IX = np.arange(59,len(GRID)-3)
B,REPS,RNG = 105,5000,20261223
DEF = ("S23","S123")
FILES = ("metrics.csv","contrasts.csv","pr_curve.csv.gz","opportunity.py","verify.py",
         "test_opportunity.py","README.md","provenance.json")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    op = gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def encode(table):
    f = io.StringIO()
    w = csv.DictWriter(f,list(table[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    return f.getvalue().encode("utf-8")


def stamp(i):
    return str(GRID[i])+":00:00Z"


def load_model():
    # Never assume that the first prediction itself supplies the preceding 23 hours.
    prefix = []
    for i,r in enumerate(read(ROOT/HISTORY)):
        if i>=IX[0]:
            break
        if i>=IX[0]-23:
            check(r["time_start_utc"]==stamp(i),"history alignment")
            prefix.append(float(r["dst_t"]))
    check(len(prefix)==23 and np.isfinite(prefix).all(),"incomplete prefix")
    lookup = {stamp(i):j for j,i in enumerate(IX)}
    truth = [None]*len(IX)
    pred = np.full((9,3,len(IX),3),np.nan)
    seen = np.zeros(pred.shape[:-1],bool)
    with gzip.open(ROOT/PRED,"rt",encoding="utf-8",newline="") as f:
        it = csv.reader(f)
        check(next(it)=="time_utc obs_t obs_h1 obs_h2 obs_h3 model seed pred_h1 pred_h2 pred_h3".split(),
              "prediction schema")
        for r in it:
            j = lookup[r[0]]
            loc = MODELS.index(r[5]),SEEDS.index(int(r[6])),j
            check(not seen[loc],"duplicate model seed hour")
            seen[loc] = True
            y = tuple(map(float,r[1:5]))
            if truth[j] is None:
                truth[j] = y
            check(truth[j]==y,"labels disagree")
            pred[loc] = r[7:10]
    check(len(IX)==17482 and seen.all() and np.isfinite(pred).all(),"prediction coverage")
    truth = np.array(truth)
    check(np.isfinite(truth).all() and np.array_equal(truth[:-1,1:],truth[1:,:-1]),"label continuity")
    ensemble = pred.mean(axis=1)
    del pred
    rmse = np.sqrt(((ensemble-truth[None,:,1:])**2).mean(axis=1))
    ref = {(r["model"],r["horizon"]):float(r["rmse_nT"]) for r in read(ROOT/REF)}
    for i,m in enumerate(MODELS):
        for h in range(3):
            check(abs(rmse[i,h]-ref[m,"h"+str(h+1)])<1e-8,"ensemble mismatch")
    return np.r_[prefix,truth[:,0],truth[-1,1:]],ensemble


def qualify(series,origins):
    """Compute eligibility using [t-23,t] only. Keep H1 first crossings as S23 negatives."""
    check(origins.min()>=23 and origins.max()+3<len(series),"history or horizon incomplete")
    quiet = np.isfinite(series) & (series > -50)
    eligible = np.convolve(quiet,np.ones(24,int),"full")[:len(series)]==24
    ready = eligible[origins]
    cross = np.zeros(len(series),bool)
    cross[1:] = eligible[:-1] & np.isfinite(series[1:]) & (series[1:]<=-50)
    future = origins[ready,None]+np.arange(1,4)
    labels = cross[future]
    check((labels.sum(1)<=1).all() and np.isfinite(series[future]).all(),"ambiguous labels")
    return ready,labels


def audit_labels(series):
    origins = np.arange(23,23+len(IX))
    ready,labels = qualify(series,origins)
    ix = IX[ready]
    direct = series[origins[ready,None]+np.arange(1,4)]<=-50
    check(np.array_equal(labels.any(1),direct.any(1)) and
          np.array_equal(labels[:,1:].any(1),~direct[:,0] & direct[:,1:].any(1)),"H1 retained")
    check(len(ix)==15070 and labels.sum(0).tolist()==[50,50,49],"opportunities")
    official = [r for r in read(ROOT/SUMMARY) if float(r["threshold_nT"])==-50 and
                r["seed_basis"]=="ensemble_mean_[42, 123, 456]"]
    check(len(official)==9 and set(r["model"] for r in official)==set(MODELS) and
          all(int(r["n_at_risk_hours"])==len(ix) and int(r["n_events"])==50 for r in official),
          "eligible count reference")
    events = sorted(r["event_time_utc"] for r in read(ROOT/LEDGER) if r["model"]==DYNAMIC
                    and float(r["threshold_nT"])==-50 and r["event_time_utc"])
    for h in (1,2,3):
        actual = [str(t) for t in GRID[ix[labels[:,h-1]]+h]]
        possible = [e for e in events if np.datetime64(e,"h")-np.timedelta64(h,"h") in GRID[ix]]
        check(actual==possible,"event ledger opportunities")
    print("PASS 17482 origins; 15070 eligible; H1/H2/H3=50/50/49; 50 ledger crossings")
    return ready,labels


def scores(ensemble,first):
    return -ensemble[:,first-1:].min(axis=1)


def make_weights():
    draw = np.random.default_rng(RNG).integers(B,size=(REPS,B))
    w = np.zeros((REPS,B),float)
    np.add.at(w,(np.arange(REPS)[:,None],draw),1)
    return w,hashlib.sha256(draw.astype("<i8").tobytes()).hexdigest()


def group_counts(score,y):
    """Descending exact-score groups. Tied negatives enter precision with the tied positives."""
    check(np.isfinite(score).all() and 0<y.sum()<len(y),"scores/labels")
    order = np.argsort(-score,kind="stable")
    start = np.r_[0,np.flatnonzero(np.diff(score[order])!=0)+1]
    total = np.diff(np.r_[start,len(y)])
    hits = np.add.reduceat(y[order].astype(np.int64),start)
    return order,start,total,hits


def measured(score,y):
    _,_,n,h = group_counts(score,y)
    p = h.sum()
    ap = np.sum(h*h.cumsum()/n.cumsum())/p
    neg = n-h
    # Positive paired with a lower-scored negative gets one point, equal score gets half.
    auc = np.sum(h*(neg.sum()-neg.cumsum()+.5*neg))/(p*neg.sum())
    return float(ap),float(auc)


def sparse(blocks):
    return "|".join(f"{i}={count}" for i,count in enumerate(np.bincount(blocks)) if count)


def curve(tag,model,score,y,block):
    order,start,n,h = group_counts(score,y)
    # Group all consecutive negative-only levels into one vertical segment at constant recall.
    jumps = np.flatnonzero(h)
    bounds = np.unique(np.r_[0,jumps,jumps+1,len(n)])
    offset = np.r_[start,len(y)]
    points = [dict(score=tag,model=model,point=0,kind="origin",levels=0,tied_levels=0,
                   max_group=0,add_tp=0,add_fp=0,tp=0,fp=0,recall=0.,precision=1.,
                   delta_recall=0.,ap_part=0.,positive_blocks="",negative_blocks="")]
    tp = fp = 0
    for j,(a,b) in enumerate(zip(bounds[:-1],bounds[1:]),1):
        loc = order[offset[a]:offset[b]]
        pos = y[loc]
        dp = int(pos.sum())
        dn = len(loc)-dp
        tp += dp
        fp += dn
        precision = tp/(tp+fp)
        inc = dp/int(y.sum())
        check(not dp or b==a+1,"recall jump merged")
        points.append(dict(score=tag,model=model,point=j,kind="jump" if dp else "negative_run",
              levels=int(b-a),tied_levels=int((n[a:b]>1).sum()),max_group=int(n[a:b].max()),
              add_tp=dp,add_fp=dn,tp=tp,fp=fp,recall=tp/int(y.sum()),precision=precision,
              delta_recall=inc,ap_part=inc*precision,positive_blocks=sparse(block[loc[pos]]),
              negative_blocks=sparse(block[loc[~pos]])))
    area = sum(p["ap_part"] for p in points)
    ap,auc = measured(score,y)
    check(abs(area-ap)<1e-13,"PR area check")
    summary = dict(score=tag,model=model,n=len(y),positives=tp,negatives=fp,prevalence=tp/len(y),
                   ap=ap,auroc=auc,unique_scores=len(n),tied_scores=int((n>1).sum()),
                   largest_tie=int(n.max()),recall_jumps=len(jumps))
    return summary,points


def resample(score,y,block,weights):
    # Only thresholds containing a positive can increase recall. Rank every sample relative
    # to those thresholds, retaining multiplicities by original calendar block.
    levels = np.unique(-score[y])
    rank = np.searchsorted(levels,-score,side="left")
    shape = len(levels)+1,weights.shape[1]
    total = np.zeros(shape)
    hit = np.zeros(shape)
    np.add.at(total,(rank,block),1)
    np.add.at(hit,(rank[y],block[y]),1)
    taken = np.cumsum(total[:-1],axis=0)
    result = np.full(len(weights),np.nan)
    for start in range(0,len(weights),128):
        cut = slice(start,start+128)
        w = weights[cut]
        inc = np.einsum("ij,kj->ik",w,hit[:-1])
        count = np.einsum("ij,kj->ik",w,taken)
        # Empty groups carry zero recall mass. Replicates without any positive are missing.
        mass = inc.sum(axis=1)
        numerator = (inc*inc.cumsum(axis=1)/np.maximum(count,1)).sum(axis=1)
        np.divide(numerator,mass,out=result[cut],where=mass>0)
    return result


def compute():
    series,ensemble = load_model()
    ready,labels = audit_labels(series)
    weights,draw_hash = make_weights()
    block = IX[ready]//168
    sizes = np.bincount(IX//168,minlength=B)
    check(sizes.tolist()==[109]+[168]*103+[69],"calendar anchoring")
    out = {"metrics":[],"contrasts":[],"pr_curve":[]}
    for tag,first in zip(DEF,(2,1)):
        y = labels[:,first-1:].any(axis=1)
        results,draws = {},{}
        for i,m in enumerate(MODELS):
            s = scores(ensemble[i,ready],first)
            metric,points = curve(tag,m,s,y,block)
            results[m] = metric["ap"]
            out["metrics"].append(metric)
            out["pr_curve"].extend(points)
            draws[m] = resample(s,y,block,weights)
            # Independent expansion of an actual resample, including all duplicated tied scores.
            copies = np.repeat(np.arange(len(block)),weights[0,block].astype(int))
            if y[copies].any():
                check(abs(measured(s[copies],y[copies])[0]-draws[m][0])<1e-12,"expanded draw")
        for ref in (MODELS[5],*MODELS[:5],*MODELS[6:-1]):
            values = draws[DYNAMIC]-draws[ref]
            valid = values[np.isfinite(values)]
            lo,hi = np.percentile(valid,[2.5,97.5],method="linear")
            row = dict(score=tag,model=DYNAMIC,reference=ref,n=len(y),positives=int(y.sum()),
                       ap_model=results[DYNAMIC],ap_reference=results[ref],
                       delta_ap=results[DYNAMIC]-results[ref],ci95_lo=lo,ci95_hi=hi,
                       block_days=7,n_blocks=B,seed=RNG,draws=REPS,valid=len(valid),missing=REPS-len(valid))
            out["contrasts"].append(row)
            if ref in ("gnn_identity","gnn_dynamic_perm"):
                print(tag,ref,"AP",row["ap_model"],row["ap_reference"],"delta",row["delta_ap"],
                      "CI",lo,hi,"valid",len(valid))
    return out,draw_hash


def inputs():
    frozen = json.loads((ROOT/"model/checksums.json").read_text(encoding="utf-8"))
    files = (PRED,SUMMARY,LEDGER,REF,HISTORY)
    paths = {name:digest(ROOT/name) for name in files}
    for name in (PRED,SUMMARY,LEDGER,REF):
        check(paths[name]==frozen[name.split("/",1)[1]]["sha256"],"input changed: "+name)
    return paths


def compare_table(out,actual):
    check(len(out)==len(actual),"length mismatch")
    for a,b in zip(out,actual):
        check(list(a)==list(b),"column order")
        for k,v in a.items():
            if isinstance(v,(float,np.floating)):
                check(abs(float(b[k])-v)<1e-12,"value mismatch: "+k)
            else:
                check(str(v)==b[k],"field mismatch: "+k)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true",help="export from study/opportunity only")
    args = ap.parse_args()
    check(not args.write or OUT!=HERE,"distribution is read-only")
    sources = inputs()
    output,draw_hash = compute()
    check(len(output["metrics"])==18 and len(output["contrasts"])==16,"row count")
    if args.write:
        OUT.mkdir(exist_ok=True,parents=True)
        for key,table in output.items():
            data = encode(table)
            if key=="pr_curve":
                (OUT/"pr_curve.csv.gz").write_bytes(gzip.compress(data,compresslevel=9,mtime=0))
            else:
                (OUT/(key+".csv")).write_bytes(data)
        info = dict(python=sys.version.split()[0],numpy=np.__version__,anchors_utc=[stamp(0),stamp(IX[0]),
                    stamp(IX[-1])],history_fields=["time_start_utc","dst_t"],
                    history_start_utc=stamp(IX[0]-23),history_last_utc=stamp(IX[0]-1),
                    block_hours=168,blocks=B,draws=REPS,seed=RNG,draws_le_int64_sha256=draw_hash,
                    source_sha256=sources)
        (OUT/"provenance.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
        for file in ("opportunity.py","verify.py","test_opportunity.py","README.md"):
            shutil.copyfile(HERE/file,OUT/file)
        (OUT/"SHA256SUMS").write_text("".join(digest(OUT/p)+"  "+p+"\n" for p in FILES),encoding="utf-8")
    else:
        info = json.loads((OUT/"provenance.json").read_text(encoding="utf-8"))
        check(sources==info["source_sha256"] and draw_hash==info["draws_le_int64_sha256"],"provenance")
    for key,table in output.items():
        filename = key + (".csv.gz" if key=="pr_curve" else ".csv")
        compare_table(table,list(read(OUT/filename)))
    print("PASS source tables and PR increments; 18 metrics, 16 paired contrasts")


if __name__=="__main__":
    main()
