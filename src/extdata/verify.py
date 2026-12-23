"""Independent checks against downloaded records, reports and frozen hashes."""
import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import math
import numpy as np
from zipfile import ZipFile

import audit
import build
from freeze import KEYS, STATIC, modules, require

HERE = Path(__file__).resolve().parent
T = 8760


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(work, data, expected):
    raw, reports = work/"raw", work/"reports"
    ref = build.reference()
    wdc, qc, _ = modules(data)
    path = work/"hourly_2025.npz"
    with np.load(path, allow_pickle=False) as f:
        require(tuple(f.files) == KEYS, "keys")
        a = {k:f[k] for k in KEYS}
    for k,v in a.items():
        shape = (68,) if k in STATIC else ((T,68,3) if k=="B" else (T,))
        dtype = "<M8[h]" if k=="time" else ("<U3" if k=="codes" else "<f8")
        require(v.dtype.str==dtype and v.shape==shape and v.flags.c_contiguous, k+" layout")
        if k in STATIC:
            require(v.tolist()==ref[k], k+" differs")
    require(len(set(a["codes"]))==68 and not set(a["codes"])&{"HER","HON","KAK","SJG"}, "station list")
    require(np.array_equal(a["time"],np.datetime64("2025-01-01T00","h")+np.arange(T)), "timeline")
    require(wdc.sha256_file(path)==(reports/"archive.sha256").read_text().split()[0], "archive sha")
    for check in (reports/"arrays.csv", expected):
        if check is not None:
            require(read_csv(check)==[{k:str(v) for k,v in r.items()} for r in build.arrays_meta(a)], "array SHA")
    print("PASS schema, 12 array SHA256, station order, frozen coordinates, 8760 UTC starts, archive integrity")
    receipts = read_csv(reports/"provenance.csv")
    require(len(receipts)==99 and len({r["url"] for r in receipts})==99, "receipts")
    for r in receipts:
        payload = (raw/r["file"]).read_bytes()
        require(hashlib.sha256(payload).hexdigest()==r["sha256"] and len(payload)==int(r["bytes"]), r["file"])
    print("PASS 99 public responses, size and SHA256")
    check_omni(raw,a)
    check_wdc(raw,a)
    check_rules(wdc,qc)
    check_events(reports,a)
    check_coverage(reports,a)
    check_pairs(reports,a)
    print("PASS all checks")


def check_omni(raw, a):
    formats = {"bz":(78,999.9), "density":(123,999.9), "speed":(129,9999.),
               "pressure":(153,99.99), "dst":(225,99999.)}
    lines = (raw/"omni2_2025.dat").read_bytes().splitlines()
    require(len(lines)==T, "row count")
    for i,row in enumerate(lines):
        require(len(row)==327 and len(row.split())==55 and
                (int(row[:4]),int(row[4:8]),int(row[8:11]))==(2025,i//24+1,i%24), "OMNI grid")
        for k,(start,fill) in formats.items():
            val = float(row[start:start+6])
            require(np.isnan(a[k][i]) if val==fill else a[k][i]==val, k+" fixed width")
    dst, flags = build.kyoto(raw)
    require(flags=={"PPX1":365} and np.array_equal(dst,a["dst"]), "Kyoto crosscheck")
    for k,n in zip(formats,(48,61,61,61,0)):
        require(np.isnan(a[k]).sum()==n, k+" missing count")
        if k in ("pressure","density","speed"):
            require(np.nanmin(a[k])>0, k+" positivity")
    print("PASS OMNI fixed-width fields, 8760 dates and hours in source order, fills, all 365 Kyoto version flags, all hourly Dst")


def check_wdc(raw, a):
    nzip = 0
    stamps = [(datetime(2025,1,1)+timedelta(hours=i)).isoformat(sep=" ") for i in range(T)]
    for j,code in enumerate(a["codes"]):
        b = a["B"][:,j]
        path = raw/(code+".zip")
        if not path.exists():
            empty = json.loads((raw/(code+".empty.json")).read_text())
            require(empty["detail"][0]["type"]=="No data for criteria." and np.isnan(b).all(), code)
            continue
        nzip += 1
        t = 0
        with ZipFile(path) as z:
            for m in range(1,13):
                lines = z.read(f"{code.lower()}2025-{m:02}.csv").decode().splitlines()
                require(any(s.strip()=="# Data Quality: Definitive" for s in lines), code+" quality")
                rows = csv.reader(s for s in lines if not s.startswith("#"))
                header = next(rows)
                require(header in (["X","Y","Z","F","datetime"],["H","D","Z","F","datetime"]), code+" header")
                for row in rows:
                    require(stamps[t]==row[4] and int(row[4][5:7])==m, code+" timestamp")
                    x,y,zval = [float(v) if v not in ("","99999.0") else math.nan for v in row[:3]]
                    if header[0]=="H":
                        x,y = x*math.cos(math.radians(y)),x*math.sin(math.radians(y))
                    for actual,val in zip(b[t],(x,y,zval)):
                        require((math.isnan(actual) and math.isnan(val)) or abs(actual-val)<1e-8, code+" XYZ")
                    t += 1
        require(t==T, "hours")
    require(nzip==15 and np.isfinite(a["B"]).all(axis=2).sum()==129590, "XYZ count")
    print("PASS independent WDC CSV reconstruction of 131400 rows, 180 definitive months, 53 empty station blocks, no additional masks")


def check_rules(wdc,qc):
    for text in ("","nan","99999","999999","88888","-99999","-999999","80000","-80000"):
        require(math.isnan(wdc.parse_float_or_sentinel(text)[0]), "sentinel")
    require(wdc.parse_float_or_sentinel("360",True)[0]==360 and wdc.parse_float_or_sentinel("361",True)[1],"angle")
    b = np.array([[x,0.,0.] for x in [17999.,18000.,48000.,52000.,52001.,53500.,53501.,75000.,75001.]]+[[1.,2.,np.nan]])
    ref = dict(f_nT=50000., xyz_nT=[50000.,0.,0.])
    for mlat, masked in [(59.99,[1,4,5,6,7]),(-60.,[1,6,7])]:
        q,m1,m2,_,_ = build.apply_qc(b,mlat,ref,qc)
        require(np.flatnonzero(m1).tolist()==[0,8] and np.flatnonzero(m2).tolist()==masked, "QC boundaries")
        require(np.isnan(q[m1|m2]).all() and q[-1,1]==2., "mask assignment")
    probes = np.array([[51400.,1400.,1400.],[49900.,2150.,0.]])
    _,_,m2,_,_ = build.apply_qc(probes,0.,ref,qc)
    require(m2.tolist()==[False,True], "component criterion")
    probe = np.array([[31000.,41000.,0.],[32000.,42000.,0.]])
    _,_,m2,_,_ = build.apply_qc(probe,0.,dict(f_nT=50000.,xyz_nT=[30000.,40000.,0.]),qc)
    require(m2.tolist()==[False,True],"magnitude criterion")
    print("PASS sentinel tests, strict QC1/QC2 inequalities, 60-degree cutoff, partial component preservation")


def check_events(reports,a):
    d = a["dst"]
    rows = read_csv(reports/"crossings.csv")
    for threshold,n,first in [(-50,32,9),(-100,6,12)]:
        sub = [r for r in rows if int(r["threshold_nT"])==threshold]
        require(sub[0]["status"]=="left_censored" and int(sub[0]["index"])==first,"left boundary")
        indices = [i for i in range(24,T) if d[i]<=threshold and np.min(d[i-24:i])>threshold]
        require(indices==[int(r["index"]) for r in sub[1:]] and len(indices)==n,"independent onset count")
        require(all(62<=i<=T-3 and str(a["time"][i])==r["time_utc"] and int(r["all_pre"])
                    for i,r in zip(indices,sub[1:])),"3-hour lead")
    d = np.zeros(T)
    d[24]=d[48]=d[73]=-50.
    d[100]=np.nan
    d[102]=-100.
    ok = audit.rows_valid(d)
    require(not ok[97:101].any() and ok.sum()==8694,"supervised gap")
    events,_ = audit.crosses(d,ok)
    require([r["index"] for r in events if r["status"]=="confirmed"]==[24,73], "re-crossing")
    require(sum(r["status"]=="gap_censored" for r in events)==2, "quiet gap")
    print("PASS 32/6 confirmed onsets, two left-censored threshold entries, quiet period, gap and eligibility tests")


def check_coverage(reports,a):
    rows=read_csv(reports/"hourly_coverage.csv")
    require(len(rows)==T,"hourly count")
    m=np.isfinite(a["B"]).all(axis=2)
    valid=np.array([int(r["active"]) for r in rows])
    require(np.array_equal(valid,m.sum(axis=1)), "hourly coverage")
    require([int(r["eligible"]) for r in rows]==[int(59<=i<T-3) for i in range(T)],"issues")
    require([int(r["valid_xyz"]) for r in read_csv(reports/"stations.csv")]==m.sum(axis=0).tolist(),"stations")
    gap_rows=read_csv(reports/"gaps.csv")
    datasets={k:m[:,j] for j,k in enumerate(a["codes"])}
    datasets.update({k:np.isfinite(a[k]) for k in audit.VARS})
    for key,expected in datasets.items():
        observed=np.ones(T,bool)
        for r in gap_rows:
            if r["field"]==key:
                i=int((np.datetime64(r["start_utc"])-a["time"][0]).astype(int))
                j=int((np.datetime64(r["end_utc"])-a["time"][0]).astype(int))
                require(j-i+1==int(r["n_hours"]) and observed[i:j+1].all(),"overlap")
                observed[i:j+1]=False
        require(np.array_equal(expected,observed),key+" gaps")
    mins=read_csv(reports/"minute_check.csv")
    usable=[r for r in mins if int(r["complete_interiors"])]
    require(len(mins)==195 and len(usable)==193 and sum(int(r["complete_interiors"]) for r in mins)==4209,"minute counts")
    require(all(float(r["mae_hour_t+0_nT"])<min(float(r["mae_hour_t-1_nT"]),float(r["mae_hour_t+1_nT"]))
                for r in usable),"hour offset")
    require({r["code"] for r in usable}==set(a["codes"][m.any(axis=0)]), "minute coverage")
    print("PASS all station and OMNI gap runs, hourly masks, 8698 issues, 4209 comparable minute-mean hours over 15 sites")


def check_pairs(reports,a):
    import itertools
    arr=a["B"][:,np.isfinite(a["B"]).any(axis=(0,2))]
    dh=np.diff(np.sqrt(arr[:,:,0]**2 + arr[:,:,1]**2),axis=0).astype(np.float32).astype(float)
    w=np.lib.stride_tricks.sliding_window_view(dh,12,axis=0)
    counts=np.zeros((T-12,3),int)
    for i,j in itertools.combinations(range(arr.shape[1]),2):
        u,v=w[:,i],w[:,j]
        mask=np.isfinite(u)&np.isfinite(v)
        n=mask.sum(axis=1)
        def center(x):
            avg=np.where(mask,x,0.).sum(axis=1)/np.maximum(n,1)
            return np.where(mask,x-avg[:,None],0.)
        x,y=center(u),center(v)
        denominator=np.sqrt((x**2).sum(axis=1)*(y**2).sum(axis=1))
        counts[:,0]+=n>=10
        ok=(n>=10)&(denominator>1e-6)
        counts[:,1]+=ok
        r=(np.sum(x*y,axis=1)/np.maximum(denominator,1e-6)).astype(np.float32)
        counts[:,2]+=ok&(r>=np.float32(.7))
    observed=np.array([[int(r[k]) for k in ("common_pairs","valid_pairs","positive_edges")]
                       for r in read_csv(reports/"hourly_coverage.csv")[12:]])
    require(np.array_equal(counts,observed),"pair counts")
    require((counts[:,1]>0).all() and (counts[59-12:-3,2]==0).sum()==3,"pair/edge distinction")
    print("PASS all 8748 complete 12-difference windows by direct common-point Pearson, no invalid-pair windows, three eligible hours without positive edges")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=Path.cwd())
    ap.add_argument("--data", type=Path, default=HERE.parent/"data")
    ap.add_argument("--expected", type=Path, help="Compare all array hashes with the delivery's arrays.csv")
    args=ap.parse_args()
    verify(args.work,args.data,args.expected)
