"""Rebuild or verify the post-hoc polar strata. No index samples, models or GPU needed."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE if HERE.parent.name != "study" else HERE.parents[1]/"evidence/state"
POLAR = OUT.parent/"polar"
SOURCES = ["outputs/"+t+"_evidence.npz" for t in ("ae","dst")] + [
    "tables/"+name+".csv" for name in ("blocks","events","alerts","alert_ledger","metrics","mean3","paired_ci")]
MODELS = ("gnn_identity","gnn_static_qd","gnn_dynamic_perm","gnn_dynamic_obs")
GRID = np.arange("2006-01-01T00","2009-01-01T00",dtype="datetime64[h]")
N, BLOCKS, DRAWS, SEED = 26242, 157, 5000, 20261223
DRAW_HASH = "fb21e9f6a561e302d46a360343e77f0530b99b484a95ebfd73a1f39e2c7f12ec"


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


def reference(table,target):
    for row in read(POLAR/"tables"/(table+".csv")):
        if (row["target"]==target and row.get("period","all")=="all"
                and row.get("seed","ensemble")=="ensemble"):
            yield row


def csv_bytes(rows):
    sink = io.StringIO()
    w = csv.DictWriter(sink, list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return sink.getvalue().encode("utf-8")


def stamp(i):
    return str(GRID[0]+np.timedelta64(int(i),"h"))+":00Z"


def block_draws():
    ids = np.random.default_rng(SEED).integers(0,BLOCKS,size=(DRAWS,BLOCKS))
    check(hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()==DRAW_HASH,"polar draw order")
    # Row zero gives the point estimate. Every other row is an uncompressed-calendar draw.
    weights = np.empty((DRAWS+1,BLOCKS))
    weights[0] = 1
    for i, row in enumerate(ids,1):
        weights[i] = np.bincount(row,minlength=BLOCKS)
    check((weights.sum(axis=1)==BLOCKS).all(),"draw size")
    return weights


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


def check_events(target,z,ix,ready,events,masks,outputs):
    available = set(ix[ready].tolist())
    opportunities = {e:tuple(h for h in (1,2,3) if e-h in available) for e in events.tolist()}
    ref = [r for r in reference("events",target) if r["confirmed_with_december"]=="1"]
    check(len(ref)==len(events) and (np.diff(events)>24).all(),"event coverage")
    for row,(e,leads) in zip(ref,opportunities.items()):
        check((row["event_start_utc"],row["event_end_utc"])==(stamp(e),stamp(e+1)) and
              int(row["opportunities"])==len(leads) and
              row["possible_leads_to_end_h"]=="|".join(map(str,leads)),"event opportunity")
    for h in (1,2,3):
        expected = {e for e,leads in opportunities.items() if h in leads}
        check(expected==set(ix[masks["H"+str(h)][:,h-1]]+h),"horizon alignment")
    for pattern, count in sorted(Counter(opportunities.values()).items()):
        outputs["opportunities"].append(dict(target=target,possible_end_leads="|".join(map(str,pattern)),
                                             n_events=count,n_ready_origins=len(pattern)*count))
    summaries = {r["model"]:r for r in reference("alerts",target)}
    ledger = {m:[] for m in MODELS}
    for row in reference("alert_ledger",target):
        if row["model"] in ledger:
            ledger[row["model"]].append(row)
    signals = z["signals"][-4:,-1]
    hits = {}
    for m,signal in zip(MODELS,signals):
        # Reproduce the fixed 3-hour chronological rule and check every ledger entry.
        triggers = ix[ready & signal.any(1)]
        issued = []
        for t in triggers.tolist():
            if not issued or t-issued[-1]>=3:
                issued.append(t)
        matched = {}
        remain = set(opportunities)
        records = [row for row in ledger[m] if row["alert_id"]]
        check(len(records)==len(issued),"alert coverage")
        for i,(t,row) in enumerate(zip(issued,records),1):
            check(int(row["alert_id"])==i and row["issue_end_utc"]==stamp(t+1) and
                  row["t_start_utc"]==stamp(t) and int(row["first_forecast_crossing_h"])==
                  np.flatnonzero(signal[t-ix[0]])[0]+1,"alert clock")
            e = next((j for j in range(t+1,t+4) if j in remain),None)
            if e is None:
                check(row["outcome"]=="false_alarm" and not row["event_start_utc"],"false alarm")
            else:
                check(row["outcome"]=="hit" and row["event_start_utc"]==stamp(e) and
                      row["event_end_utc"]==stamp(e+1) and int(row["lead_to_end_h"])==e-t
                      and int(row["lead_to_start_h"])==e-t-1,"hit/lead mismatch")
                remain.remove(e)
                matched[e] = e-t
        missing = {stamp(e):"miss" if opportunities[e] else "unforecastable" for e in remain}
        other = [r for r in ledger[m] if not r["alert_id"]]
        check(len(other)==len(missing) and
              {r["event_start_utc"]:r["outcome"] for r in other}==missing,"missed events")
        counts = Counter(matched.values())
        expected = dict(eligible_issue_hours=len(available),trigger_hours=len(triggers),
                        suppressed=len(triggers)-len(issued), alerts=len(issued),hits=len(matched),
                        false_alarms=len(issued)-len(matched),events_all=len(events),
                        events_eligible=sum(bool(x) for x in opportunities.values()),
                        events_complete=sum(len(x)==3 for x in opportunities.values()),
                        misses_all=len(remain),hits_lead_end_1=counts[1],
                        hits_lead_end_2=counts[2],hits_lead_end_3=counts[3])
        check(all(int(summaries[m][k])==v for k,v in expected.items()),"alert totals")
        hits[m] = {e for e,h in matched.items() if h>=2}
    dynamic,identity = hits[MODELS[-1]],hits[MODELS[0]]
    outputs["early_overlap"].append(dict(target=target,events=len(events),eligible=sum(bool(v) for v in opportunities.values()),
        dynamic_early=len(dynamic),identity_early=len(identity),both=len(dynamic & identity),
        dynamic_only=len(dynamic-identity),identity_only=len(identity-dynamic),
        neither=len(set(opportunities)-dynamic-identity)))


def validate_scores(z,target,names,errors):
    means = {r["model"]:r for r in reference("mean3",target)}
    metrics = {(r["model"],int(r["h"])):r for r in reference("metrics",target)}
    rmse = np.sqrt((errors**2).mean(1))
    mae = np.abs(errors).mean(1)
    # Frozen aggregate second moments suffice to check correlation without reconstructing any index.
    yy,ye = np.moveaxis(z["moments"][:,3,0,:2,:],1,0)
    ee = ((errors-errors.mean(1,keepdims=True))**2).sum(1)
    corr = (yy+ye)/np.sqrt(yy*(yy+2*ye+ee))
    for j,m in enumerate(names):
        check(int(means[m]["n"])==N and abs(float(means[m]["rmse_mean3"])-rmse[j].mean())<1e-9,
              "full mean3 "+m)
        for h in (1,2,3):
            row = metrics[m,h]
            check(int(row["n"])==N and all(abs(float(row[k])-v[j,h-1])<1e-9
                  for k,v in (("rmse",rmse),("mae",mae),("r",corr))),"full metrics "+m)


def summaries(values):
    selected = np.isfinite(values[1:])
    ok = int(selected.sum())
    lo,hi = (np.percentile(values[1:][selected],[2.5,97.5],method="linear")
             if ok else (None,None))
    return values[0],lo,hi,ok


def calculate(loss,mask,block,weights,full_n,mode):
    """One issue block per row. Add losses, then apply square root to each horizon."""
    counts = np.zeros((BLOCKS,3))
    sums = np.zeros((BLOCKS,3,len(MODELS)))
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


def evaluate(target,z,weights,outputs):
    ix,ready,events = z["indices"],z["ready"],z["events"]
    names = z["models"].tolist()
    check(len(GRID)==26304 and np.array_equal(ix,np.arange(59,len(GRID)-3)) and
          np.array_equal(GRID[ix],z["t_start"]) and ready.dtype==bool and ready.shape==(N,) and
          names[-4:]==list(MODELS) and np.array_equal(z["seeds"],[42,123,456]),"grid or model order")
    masks = groups(ix,ready,events)
    check_events(target,z,ix,ready,events,masks,outputs)
    # Residuals share their observation across seeds. Mean residual = mean prediction - observation.
    errors = z["errors"].mean(axis=1)
    check(errors.shape==(8,N,3) and np.isfinite(errors).all(),"ensemble residuals")
    validate_scores(z,target,names,errors)
    loss = errors[-4:].transpose(1,2,0)**2
    block = ix//168
    sizes = np.bincount(block,minlength=BLOCKS)
    refs = list(reference("blocks",target))
    check(len(refs)==BLOCKS,"block length")
    for b,row in enumerate(refs):
        check(int(row["block"])==b and int(row["n"])==sizes[b] and row["start_utc"]==stamp(b*168)
              and row["end_exclusive_utc"]==stamp(min(len(GRID),(b+1)*168)),"calendar blocks")
    full_n = np.einsum("ib,b->i",weights,sizes)
    check(full_n[0]==N and (full_n>0).all(),"bootstrap rows")
    paired = {(r["right"],r["h"]):r for r in reference("paired_ci",target) if r["left"]==MODELS[-1]}
    gains = {}
    for layer,mask in masks.items():
        mode = "mean3" if layer in ("A","B","C","all") else "aligned"
        n,rmse,pooled,g,horizons = calculate(loss,mask,block,weights,full_n,mode)
        gains[layer] = g
        valid = n.sum(axis=1)>0
        info = dict(target=target,layer=layer,n_origins=int(mask.any(1).sum()),n_channels=int(mask.sum()),
                    n_h1=int(n[0,0]),n_h2=int(n[0,1]),n_h3=int(n[0,2]),blocks=len(np.unique(block[mask.any(1)])))
        for j,m in enumerate(MODELS):
            outputs["rmse"].append(dict(**info,model=m,rmse_rule=mode,rmse=rmse[0,j],
                pooled_rmse=pooled[0,j],**{"rmse_h"+str(h+1):horizons[0,h,j] if n[0,h] else None for h in range(3)}))
        for j,m in enumerate(MODELS[:-1]):
            d,dl,dh,dn = summaries(rmse[:,-1]-rmse[:,j])
            gain,gl,gh,gn = summaries(np.where(valid,g[:,j],np.nan))
            outputs["contrasts"].append(dict(**info,control=m,rmse_rule=mode,dynamic_rmse=rmse[0,-1],
                control_rmse=rmse[0,j],delta_rmse=d,delta_lo=dl,delta_hi=dh,delta_valid=dn,
                G=gain,G_lo=gl,G_hi=gh,G_valid=gn))
            if layer=="all":
                for h,label in enumerate(("1","2","3","mean3")):
                    row = paired[m,label]
                    val = rmse if label=="mean3" else horizons[:,h]
                    expected = [float(row[k]) for k in ("delta_rmse","ci025","ci975")]
                    check(np.allclose(summaries(val[:,-1]-val[:,j])[:3],expected,atol=1e-9,rtol=1e-10)
                          and int(row["draws"])==DRAWS and int(row["rng_seed"])==SEED,"paired CI "+m+label)
    add_err = np.max(np.abs(gains["A"]+gains["B"]+gains["C"]-gains["all"]))
    check(add_err<1e-9 and np.allclose(gains["H2"]+gains["H3"],gains["H23"],atol=1e-10,rtol=0),
          "gain additivity")
    print(target,"PASS all ensemble metrics, graph ledgers, opportunities, paired CIs; max G closure error",add_err)
    print(outputs["early_overlap"][-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="export tables; default reads and verifies only")
    args = parser.parse_args()
    hashes = {"../polar/"+f:digest(POLAR/f) for f in SOURCES}
    weights = block_draws()
    outputs = {k:[] for k in ("rmse","contrasts","early_overlap","opportunities")}
    print("Python",sys.version.split()[0],"NumPy",np.__version__,"draws SHA256",DRAW_HASH)
    for target in ("ae","dst"):
        with np.load(POLAR/"outputs"/(target+"_evidence.npz"),allow_pickle=False) as z:
            evaluate(target,z,weights,outputs)
    if args.write:
        OUT.mkdir(exist_ok=True,parents=True)
        for key,rows in outputs.items():
            (OUT/(key+".csv")).write_bytes(csv_bytes(rows))
        if OUT!=HERE:
            for name in ("state.py","test_state.py","README.md"):
                shutil.copyfile(HERE/name,OUT/name)
        manifest = dict(python=sys.version.split()[0],numpy=np.__version__,block_hours=168,blocks=BLOCKS,
                        seed=SEED,draws=DRAWS,draws_sha256=DRAW_HASH,sha256=hashes)
        for name in [k+".csv" for k in outputs]+["state.py","test_state.py","README.md"]:
            hashes[name] = digest(OUT/name)
        (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
        print("PASS wrote aggregate tables and relative SHA-256 manifest")
    else:
        saved = json.loads((OUT/"manifest.json").read_text(encoding="utf-8"))
        check(saved["draws_sha256"]==DRAW_HASH and saved["seed"]==SEED,"draw manifest")
        for name,expected in saved["sha256"].items():
            check(digest(OUT/name)==expected,"hash mismatch "+name)
        for key,rows in outputs.items():
            original = list(read(OUT/(key+".csv")))
            check(len(rows)==len(original),"row count "+key)
            for a,b in zip(rows,original):
                check(a.keys()==b.keys() and all((b[k]=="") if v is None else
                      (b[k]==str(v) or (not isinstance(v,str) and np.isclose(float(b[k]),v,rtol=1e-10,atol=1e-9)))
                      for k,v in a.items()),"verification "+key)
        print("PASS all 4 aggregate tables agree; files and sibling inputs verified read-only")


if __name__=="__main__":
    main()
