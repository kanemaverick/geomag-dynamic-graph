"""Offline verification from compact PR paths and block counts alone. No forecasts required."""
import sys
sys.dont_write_bytecode = True
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"evidence/opportunity" if HERE.parent.name=="study" else HERE
B = 105
SAMPLES = 5000
SEED = 20261223
DYN = "gnn_dynamic_obs"


def check(ok,why):
    if not ok:
        raise AssertionError(why)


def close(x,y):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),atol=1e-12,rtol=0)


def hashes():
    expected = {"README.md","metrics.csv","contrasts.csv","pr_curve.csv.gz","provenance.json",
                "opportunity.py","verify.py","test_opportunity.py","threshold.py","threshold.csv"}
    for row in (OUT/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        value,name = row.split("  ",1)
        check(name in expected,"hash list")
        expected.remove(name)
        check(hashlib.sha256((OUT/name).read_bytes()).hexdigest()==value,"file hash "+name)
    check(not expected,"missing SHA256")


def read(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(OUT/name,"rt",encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def parse(encoded):
    counts = np.zeros(B,np.int64)
    if encoded:
        for pair in encoded.split("|"):
            j,n = map(int,pair.split("="))
            check(0<=j<B and n>0 and counts[j]==0,"block tally")
            counts[j] = n
    return counts


def score_path(rows,ref):
    def arr(k):
        return np.array([float(r[k]) for r in rows])
    pos,neg = [np.stack([parse(r[s]) for r in rows]) for s in ("positive_blocks","negative_blocks")]
    dp,dn = pos.sum(1),neg.sum(1)
    p,n = dp.cumsum(),dn.cumsum()
    close(arr("point"),np.arange(len(p)))
    close(arr("add_tp"),dp)
    close(arr("add_fp"),dn)
    close(arr("tp"),p)
    close(arr("fp"),n)
    check((p[0],n[0],rows[0]["kind"])==(0,0,"origin"),"invalid PR origin")
    for i,row in enumerate(rows[1:],1):
        if dp[i]:
            check(row["kind"]=="jump" and int(row["levels"])==1 and
                  int(row["max_group"])==dp[i]+dn[i],"split tied threshold")
        else:
            check(row["kind"]=="negative_run" and dn[i]>0,"negative segment")
    check(p[-1]==int(ref["positives"]) and n[-1]==int(ref["negatives"]) and
          p[-1]+n[-1]==int(ref["n"]),"cohort")
    close([arr("levels").sum(),arr("tied_levels").sum(),arr("max_group").max(),(dp>0).sum()],
          [ref["unique_scores"],ref["tied_scores"],ref["largest_tie"],ref["recall_jumps"]])
    close(ref["prevalence"],p[-1]/(p[-1]+n[-1]))
    recall = p/p[-1]
    precision = np.r_[1.,p[1:]/(p[1:]+n[1:])]
    step = np.diff(recall,prepend=0.)
    close(arr("recall"),recall)
    close(arr("precision"),precision)
    close(arr("delta_recall"),step)
    close(arr("ap_part"),step*precision)
    # PR is integrated as jumps at the NEW precision. ROC uses half credit for ties.
    ap = np.sum(step*precision)
    auc = np.sum(np.diff(n/n[-1])*(recall[:-1]+recall[1:])/2)
    close([ref["ap"],ref["auroc"]],[ap,auc])
    return ap,pos,neg


def weighted_paths(pos,neg,counts):
    """Accumulate all plotted vertices, including constant-recall segments, in small batches."""
    result = np.full(len(counts),np.nan)
    for i in range(0,len(counts),64):
        cut = slice(i,i+64)
        w = counts[cut]
        tp = np.cumsum(np.einsum("ik,jk->ij",w,pos),axis=1)
        fp = np.cumsum(np.einsum("ik,jk->ij",w,neg),axis=1)
        recall = tp / np.maximum(tp[:,[-1]],1)
        precision = tp / np.maximum(tp+fp,1)
        area = (np.diff(recall,axis=1)*precision[:,1:]).sum(axis=1)
        result[cut] = np.where(tp[:,-1]>0,area,np.nan)
    return result


def check_example(curves):
    """Check four-way totals and the selected TP count against the PR staircase."""
    saved = {}
    for r in read("threshold.csv"):
        tag,m = key = r["score"],r["model"]
        check(key not in saved and int(r["n_eligible"])==15070 and float(r["score_cut_nT"])==50,
              "example key")
        v = np.array([int(r[k]) for k in ("no_cross_3h","h1","h2","h3")])
        saved[key] = v
        n = int(r["n_triggered"])
        check(n==v.sum() and (v>=0).all() and (v<=[14921,50,50,49]).all(),"category counts")
        # A cutoff may be inside a compressed run of thresholds adding negatives only.
        added = 0
        for p in curves[key]:
            count = int(p["tp"])+int(p["fp"])
            if count<=n:
                added = int(p["tp"])
            else:
                check(count-int(p["add_tp"])-int(p["add_fp"])==n or p["kind"]=="negative_run",
                      "split score tie")
                break
        check(added==v[(2 if tag=="S23" else 1):].sum(),"example positive count")
    check(set(saved)==set(curves),"example coverage")
    for tag,m in saved:
        check((saved["S23",m]<=saved["S123",m]).all(),"threshold nesting")


def main():
    hashes()
    provenance = json.loads((OUT/"provenance.json").read_text(encoding="utf-8"))
    draws = np.random.default_rng(SEED).choice(B,(SAMPLES,B),replace=True)
    check(hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()==provenance["draws_le_int64_sha256"],
          "block draw IDs")
    weights = np.stack([np.bincount(x,minlength=B) for x in draws])
    curves = {}
    for r in read("pr_curve.csv.gz"):
        curves.setdefault((r["score"],r["model"]),[]).append(r)
    check_example(curves)
    estimates,replicates,by_tag = {},{},{}
    for r in read("metrics.csv"):
        tag,model = key = r["score"],r["model"]
        check(key not in estimates and int(r["n"])==15070 and
              int(r["positives"])=={"S23":99,"S123":149}[tag],"label")
        a,pos,neg = score_path(curves.pop(key),r)
        estimates[key] = a
        counts = np.stack([pos.sum(0),neg.sum(0)])
        np.testing.assert_array_equal(counts,by_tag.setdefault(tag,counts))
        replicates[key] = weighted_paths(pos,neg,weights)
    check(not curves and len(estimates)==18,"metrics coverage")
    np.testing.assert_array_equal(by_tag["S23"].sum(0),by_tag["S123"].sum(0))
    check((by_tag["S23"][0]<=by_tag["S123"][0]).all(),"positive nesting by block")
    pending = {k for k in estimates if k[1]!=DYN}
    for r in read("contrasts.csv"):
        tag,m,c = r["score"],r["model"],r["reference"]
        pending.remove((tag,c))
        check(m==DYN and int(r["n"])==15070 and int(r["positives"])==by_tag[tag][0].sum(),"contrast")
        check([int(r[k]) for k in ("block_days","n_blocks","seed","draws")]==[7,B,SEED,SAMPLES],"design")
        d = replicates[tag,m]-replicates[tag,c]
        ok = d[np.isfinite(d)]
        check(int(r["valid"])==len(ok) and int(r["missing"])==SAMPLES-len(ok),"missing draws")
        lo,hi = np.quantile(ok,[.025,.975],method="linear")
        x,y = estimates[tag,m],estimates[tag,c]
        close([r[k] for k in ("ap_model","ap_reference","delta_ap","ci95_lo","ci95_hi")],
              [x,y,x-y,lo,hi])
        if c=="gnn_identity":
            print(f"{tag}: AP {x:.9f} vs {y:.9f}, difference {x-y:+.9f} [{lo:+.9f}, {hi:+.9f}]")
    check(not pending,"contrasts coverage")
    print("PASS SHA-256, 18 PR jump integrals and AUROCs, 16 paired 5000-draw intervals, 18 threshold rows")


if __name__=="__main__":
    main()
