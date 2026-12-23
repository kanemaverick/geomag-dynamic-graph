"""Offline paired readout summaries from anonymous station weights. Python and NumPy only."""
import os
for env in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[env] = "1"

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE if HERE.parent.name!="study" else HERE.parents[1]/"evidence/readout"
ARMS = ("event","quiet","risk")
REGIONS = ("auroral_65_75","auroral_nightside","nightside_18_06")
CONTRASTS = ((0,1),(0,2),(2,1))
BASES = ("available","common")
SEED, DRAWS = 20261223,5000


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(131072),b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    op = gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def encode(table):
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    return f.getvalue().encode("utf-8")


def region_flags(mlat,mlt):
    latitude = np.abs(mlat)
    aurora = (latitude>=65)&(latitude<=75)
    night = (mlt>=18)|(mlt<=6)
    return aurora,night


def unpack(records):
    """Expect one row per matched timestamp and anonymous station, with stable station order."""
    ids = sorted({int(r["event_id"]) for r in records})
    check(len(ids)==49 and len(records)==49*2*3*68,"derived table size")
    shape = (len(ids),2,3,68)
    x = np.full(shape,np.nan,dtype=np.float32)
    valid,aur,night = [np.zeros(shape,bool) for _ in range(3)]
    base = {}
    starts = set()
    for r in records:
        eid,lead,arm,j = int(r["event_id"]),int(r["lead_h"]),ARMS.index(r["arm"]),int(r["station"])
        check(lead in (1,2) and 1<=j<=68,"derived key")
        t = np.datetime64(r["hour_start_utc"],"h")
        anchor = np.datetime64(r["anchor_start_utc"],"h")
        check(t+np.timedelta64(lead,"h")==anchor and anchor==base.setdefault((eid,arm),anchor),
              "time alignment")
        starts.add(t)
        i = ids.index(eid),lead-1,arm,j-1
        check(np.isnan(x[i]) and all(r[k] in ("0","1") for k in ("valid","auroral","night")),
              "duplicate or flag")
        x[i] = float(r["weight"])
        valid[i],aur[i],night[i] = [r[k]=="1" for k in ("valid","auroral","night")]
    check(len(starts)==294 and np.all(np.diff([base[k,0] for k in ids])>=np.timedelta64(48,"h")),
          "hour uniqueness / event spacing")
    check((aur==aur[0,0,0]).all() and np.isfinite(x).all() and (x>=0).all() and
          (x[~valid]==0).all() and np.allclose(x.sum(-1),1,atol=3e-7,rtol=0),"station weights")
    return ids,x,valid,aur,night


def measure(x,valid,aur,night):
    """Dimensions event, lead, arm, station. Common support is set before region membership."""
    intersection = valid.all(axis=2,keepdims=True)
    keep = intersection.any(axis=-1).all(axis=(1,2))
    masks = {"available":valid,"common":np.broadcast_to(intersection,valid.shape)}
    result = {}
    for basis,mask in masks.items():
        a = x if basis=="available" else x.astype(float)
        total = mask.sum(axis=-1)
        denom = np.where(mask,a,0).sum(-1) if basis=="common" else np.ones(total.shape)
        check((denom[total>0]>0).all(),"vanishing supported weight")
        for key,region in zip(REGIONS,(aur,aur&night,night)):
            inside = mask & region
            count = inside.sum(-1)
            # Match the original float32 reduction of the compressed selection for available.
            weight = np.array([v[r].sum() for v,r in zip(a.reshape(-1,a.shape[-1]),
                               inside.reshape(-1,a.shape[-1]))],float).reshape(total.shape)
            share = weight / np.where(denom>0,denom,1)
            uniform = count / np.maximum(total,1)
            excess = np.where(total>0,share-uniform,np.nan)
            check(np.all(excess[(count==0)&(total>0)]==0),"empty region")
            result[basis,key] = total,count,share,uniform,excess
    return keep,result


def paired(excess):
    """Average the two lags before drawing events. The same sampled IDs serve all three pairs."""
    check(excess.ndim==3 and excess.shape[1:]==(2,3) and np.isfinite(excess).all(),"paired sample")
    means = excess.mean(axis=1)
    draws = np.random.default_rng(SEED).integers(0,len(means),size=(DRAWS,len(means)))
    for a,b in CONTRASTS:
        delta = means[:,a]-means[:,b]
        lo,hi = np.percentile(delta[draws].mean(1),[2.5,97.5],method="linear")
        yield ARMS[a]+"_minus_"+ARMS[b],delta.mean()*100,lo*100,hi*100


def tables(ids,x,valid,aur,night):
    keep,measures = measure(x,valid,aur,night)
    check(keep.any(),"all intersections empty")
    effects,levels,counts,distribution = [],[],[],[]
    for (basis,region),(total,n,w,u,excess) in measures.items():
        use = keep if basis=="common" else np.ones_like(keep)
        fields = dict(region=region,basis=basis,n_events=int(use.sum()))
        for label,point,lo,hi in paired(excess[use]):
            effects.append(dict(**fields,contrast=label,estimate_pp=point,ci95_lo_pp=lo,ci95_hi_pp=hi,
                                unit="percentage_points"))
        for j,arm in enumerate(ARMS):
            levels.append(dict(**fields,arm=arm,n_hours=2*int(use.sum()),
                empty_hours=int((n[use,:,j]==0).sum()),mean_valid=total[use,:,j].mean(),
                mean_in_region=n[use,:,j].mean(),mean_weight_pct=w[use,:,j].mean()*100,
                mean_uniform_pct=u[use,:,j].mean()*100,mean_excess_pp=excess[use,:,j].mean()*100))
    sets = {arm:valid[:,:,i] for i,arm in enumerate(ARMS)}
    for a,b in CONTRASTS:
        sets[ARMS[a]+"_and_"+ARMS[b]] = valid[:,:,a]&valid[:,:,b]
    sets["common"] = valid.all(axis=2)
    for i,eid in enumerate(ids):
        for h in range(2):
            counts.append(dict(event_id=eid,lead_h=h+1,keep_common=int(keep[i]),
                          **{k:int(v[i,h].sum()) for k,v in sets.items()}))
    for k,v in sets.items():
        a = v.sum(-1).ravel()
        q1,q2,q3 = np.percentile(a,[25,50,75],method="linear")
        distribution.append(dict(station_set=k,n=len(a),mean=a.mean(),minimum=a.min(),q1=q1,
                                 median=q2,q3=q3,maximum=a.max(),empty=int((a==0).sum())))
    return dict(effect=effects,levels=levels,station_counts=counts,availability=distribution)


SEED_KEYS = ("42","123","456")
CHECK_REGIONS = REGIONS+("low_mid_lt50","dayside_06_18")
FILES = ("replay.py","verify.py","test_readout.py","README.md","audit.json","readout.csv.gz",
         "differences.csv.gz","effect.csv","levels.csv","station_counts.csv","availability.csv")


def check_differences(data,outputs,ids,x,valid,aur,night):
    """Recompute prediction agreement and archived quiet-reference contrasts from signed CPU−GPU gaps."""
    ix = {k:i for i,k in enumerate(ids)}
    pred = np.full((len(ids),2,3,3,3),np.nan)
    gap = np.full((len(ids),2,2,5),np.nan)
    check(len(data)==294,"alignment diagnostics")
    for r in data:
        i,h,a = ix[int(r["event_id"])],int(r["lead_h"])-1,ARMS.index(r["arm"])
        check(h in (0,1) and np.isnan(pred[i,h,a]).all(),"difference key")
        pred[i,h,a] = [[float(r[f"seed_{seed}_h{j}_nT"]) for j in (1,2,3)] for seed in SEED_KEYS]
        if a<2:
            gap[i,h,a] = [float(r[g+"_pp"]) for g in CHECK_REGIONS]
        else:
            check(not any(r[g+"_pp"] for g in CHECK_REGIONS),"no GPU region reference for risk")
    check(np.isfinite(pred).all() and np.isfinite(gap).all(),"diagnostics coverage")
    _,values = measure(x,valid,aur,night)
    result = []
    for j,g in enumerate(REGIONS):
        cpu_excess = values["available",g][-1]
        gpu_excess = cpu_excess.copy()
        gpu_excess[:,:,:2] -= gap[:,:,:,j]/100
        # Only the event/quiet pair has archived GPU attention.
        _,point,lo,hi = next(paired(gpu_excess))
        cpu, = [r for r in outputs["effect"] if r["region"]==g and r["basis"]=="available"
                and r["contrast"]=="event_minus_quiet"]
        result.append(dict(region=g,estimate_pp=cpu["estimate_pp"]-point,
                           ci95_lo_pp=cpu["ci95_lo_pp"]-lo,ci95_hi_pp=cpu["ci95_hi_pp"]-hi))
    d = np.abs(pred)
    e = np.abs(pred.mean(-2))
    return dict(max_sector_excess_abs_pp=np.abs(gap).max(),gpu_sector_counts_checked=gap.size,
                prediction_values=d.size,ensemble_values=e.size,
                max_seed_abs_nT=d.max(),max_ensemble_abs_nT=e.max(),
                by_seed_abs_max_nT=d.max(axis=(0,1,2,4)).tolist(),
                by_arm_ensemble_abs_max_nT=e.max(axis=(0,1,3)).tolist(),
                baseline_cpu_minus_gpu_pp=result)


def compare(a,b):
    if isinstance(a,dict):
        check(set(a)==set(b),"field names")
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        check(len(a)==len(b),"record count")
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,(float,np.floating)):
        check(abs(a-float(b))<=1e-9,"value mismatch")
    else:
        check(str(a)==str(b),"label or count")


def recheck(records,differences,audit):
    arrays = unpack(records)
    outputs = tables(*arrays)
    calculated = check_differences(differences,outputs,*arrays)
    compare(calculated,{k:audit[k] for k in calculated})
    check(audit["mask_bits_checked"]==len(records) and
          audit["mask_mismatches"]==audit["gpu_sector_count_mismatches"]==
          audit["gpu_station_count_mismatches"]==0,"recorded mask audit")
    check(audit["seeds"]==list(map(int,SEED_KEYS)) and audit["arms"]==list(ARMS),"seed and arm order")
    return outputs


def main():
    expected = {line[66:]:line[:64] for line in (OUT/"SHA256SUMS").read_text().splitlines()}
    check(set(expected)==set(FILES),"manifest coverage")
    for file in FILES:
        check(sha(OUT/file)==expected[file],"SHA-256 "+file)
    audit = json.loads((OUT/"audit.json").read_text(encoding="utf-8"))
    result = recheck(list(rows(OUT/"readout.csv.gz")),list(rows(OUT/"differences.csv.gz")),audit)
    for name,table in result.items():
        compare(table,list(rows(OUT/(name+".csv"))))
    print("PASS SHA-256, recomputed tables, CPU vs archive prediction gaps, quiet-reference intervals")
    print("region / basis / contrast / percentage points [95% CI]")
    for r in result["effect"]:
        print(r["region"],r["basis"],r["contrast"],
              f'{r["estimate_pp"]:.6f} [{r["ci95_lo_pp"]:.6f}, {r["ci95_hi_pp"]:.6f}]')
    print("Empty sectors:",sum(r["empty_hours"] for r in result["levels"]),
          "Excluded events:",sum(not r["keep_common"] for r in result["station_counts"])//2)
    print("CPU vs GPU archive max abs nT, single then ensemble:",
          audit["max_seed_abs_nT"],audit["max_ensemble_abs_nT"])


if __name__=="__main__":
    main()
