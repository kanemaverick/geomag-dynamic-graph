#!/usr/bin/env python3
"""Supplemental audit. Run from evidence with python -B audit/substorm_matmul.py.
Optional --archive points to an authorized copy of raw_wdc/ and processed/.
No archive or station observations are written. Only diagnostics are printed.
"""
import argparse
import csv
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import platform
import sys
import warnings
import zipfile

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

BANDS = (("base_-55_-35",-55,-35),("pre_-15_-5",-15,-5),("post_+5_+15",5,15))
CATEGORIES = ("divide by zero", "overflow", "invalid value")


def check(ok, text):
    if not ok:
        raise ValueError(text)


def load(root):
    src = root / "src"
    sys.path.insert(0,str(src))
    f = src / "03_network_analysis.py"
    spec = importlib.util.spec_from_file_location("audited_window",f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    check((mod.MIN_VALID_MINUTES,mod.MIN_VALID_STATIONS,mod.MIN_VALID_PAIRS,
           mod.WINDOW_LEN,mod.PRIMARY_THRESHOLD)==(25,10,45,30,.7),"rules changed")
    return mod.compute_pairwise_corr_window


def warning_counts(records, statements=None):
    result = Counter()
    for w in records:
        msg = str(w.message)
        key = msg.split(" encountered")[0]
        check(w.category is RuntimeWarning and key in CATEGORIES and
              msg == key+" encountered in matmul","unexpected warning: "+msg)
        op = statements[w.lineno] if statements is not None else "product"
        result[op,key] += 1
    return result


def trigger():
    print("warning counts in order:",", ".join(CATEGORIES))
    for dtype in (np.float64,np.float32,np.int64):
        for width in (7,8,12,24):
            a = np.ones((30,width),dtype=dtype)
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                x = a.T @ a
            counts = warning_counts(rec)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                y = np.einsum("ij,ik->jk",a,a,optimize=False)
            check(np.all(x==30) and np.array_equal(x,y),"ones control mismatch")
            print("ones",dtype.__name__,width,"matmul",
                  [counts["product",k] for k in CATEGORIES],"einsum 0, entries 30")


def scalar(window):
    # Plain Python, no array dot products. Recenter on each pair's intersection.
    columns = list(zip(*window.tolist()))
    good = [{k for k,x in enumerate(col) if math.isfinite(x)} for col in columns]
    counts = [len(s) for s in good]
    active = [s if len(s)>=25 else set() for s in good]
    n = sum(bool(s) for s in active)
    common = [[len(a & b) for b in active] for a in active]
    pairs = {}
    if n>=10:
        for i,a in enumerate(active):
            for j in range(i+1,len(active)):
                if common[i][j]<25:
                    continue
                idx = sorted(a & active[j])
                def centered(col):
                    vals = [col[k]-col[idx[0]] for k in idx]
                    avg = math.fsum(vals)/len(vals)
                    return [v-avg for v in vals]
                x,y = centered(columns[i]),centered(columns[j])
                xx,yy = (math.fsum(q*q for q in v) for v in (x,y))
                if min(xx,yy)<=1e-12:
                    continue
                r = math.fsum(u*v for u,v in zip(x,y))/math.sqrt(xx*yy)
                pairs[i,j] = max(-1.,min(1.,r))
    return counts,n,common,pairs


class Audit:
    def __init__(self,fn):
        self.fn = fn
        self.warn = Counter()
        self.err = 0.
        self.n = self.pairs = self.rejected = 0
        self.active = []
        lines = Path(fn.__code__.co_filename).read_text(encoding="utf-8").splitlines()
        self.ops = {i:s.strip().split()[0] for i,s in enumerate(lines,1) if " @ " in s}

    def one(self,w):
        counts,n,common,pairs = scalar(w)
        # Inspect original temporaries read-only, without rewriting the routine.
        values = {}
        target = self.fn.__code__
        def capture(frame,event,arg):
            if event=="return" and frame.f_code is target:
                for name in ("st_counts","N","Sx","Sxx","Sxy","Z","M"):
                    if name in frame.f_locals:
                        values[name] = frame.f_locals[name]
        previous = sys.getprofile()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            sys.setprofile(capture)
            try:
                r,valid,na,nv = self.fn(w)
            finally:
                sys.setprofile(previous)
        self.warn.update(warning_counts(rec,self.ops))
        self.n += 1
        self.active.append(n)
        check(np.array_equal(counts,values["st_counts"]) and n==na,"station count")
        check(nv==len(pairs),"valid pair count")
        if n>=10:
            check(np.array_equal(values["N"],common),"common sample count")
            z,m = values["Z"],values["M"]
            for k,a,b in (("Sx",z,m),("Sxx",z*z,m),("Sxy",z,z)):
                # Auxiliary direct contraction, no optimized BLAS path.
                ref = np.einsum("ki,kj->ij",a,b,optimize=False)
                scale = np.einsum("ki,kj->ij",abs(a),abs(b),optimize=False)
                check(np.isfinite(values[k]).all() and
                      np.all(abs(values[k]-ref)<=1e-13*np.maximum(1.,scale)),k+" product")
        if nv<45:
            self.rejected += 1
            check(not valid.any() and np.isnan(r).all(),"masked window")
            return math.nan
        check(set(zip(*np.where(valid)))==set(pairs),"pair identity")
        self.pairs += nv
        for ij,s in pairs.items():
            v = float(r[ij])
            check(math.isfinite(v) and abs(v-s)<=1e-10,"Pearson mismatch")
            self.err = max(self.err,abs(v-s))
            check(all((v>=q)==(s>=q) for q in (.5,.6,.7,.8)) and
                  (abs(v)>=.7)==(abs(s)>=.7),"edge classification")
        return sum(v>=.7 for v in pairs.values())/nv

    def report(self,label):
        print(label,"windows",self.n,"masked",self.rejected,"active",min(self.active),
              max(self.active),"valid pairs scored",self.pairs,"max_abs_dr",f"{self.err:.4g}")
        print("matmul warnings",sum(self.warn.values()),
              {op:[self.warn[op,k] for k in CATEGORIES] for op in ("N","Sx","Sxx","Sxy")})


def synthetic(fn):
    rng = np.random.default_rng(12345)
    w = rng.normal(0.,10.,(30,12))+20000.
    w[:,:4] += rng.normal(0.,25.,(30,1))
    w[:2,0] = w[5:8,1] = w[10:12,2] = w[:10,11] = np.nan
    a = Audit(fn)
    a.one(w)
    check(a.pairs==55 and a.active==[11],"original unit fixture")
    a.report("original fixture")
    a = Audit(fn)
    # Staggered gaps, 20 shared samples, a column constant only on the
    # intersection, inactive and constant columns, high offset and both tails.
    x = rng.normal(size=(30,16))+1e9
    x[:5,0] = x[5:10,1] = x[:,2] = x[:6,5] = np.nan
    x[:,3] = 1e9
    x[5:,4] = 1e9
    x[:,6] = 2e9-x[:,7]
    x[:,8] = x[:,9]
    counts,n,common,pairs = scalar(x)
    check(counts[:6]==[25,25,0,30,30,24] and common[0][1]==20 and
          (0,4) not in pairs and (1,4) in pairs and (6,7) in pairs,"boundary fixture")
    a.one(x)
    a.one(x[:,6:].copy())                      # 10 stations, exactly 45 pairs
    a.one(x[:,7:].copy())                      # 9 stations
    x[:,6] = 0.
    a.one(x[:,6:].copy())                      # 10 stations, 36 usable pairs
    a.one(np.full((30,24),np.nan))
    check(a.rejected==3,"failed minimum checks")
    a.report("boundary fixtures")


def selection(source):
    def rows(file):
        data = (source/file).read_bytes().replace(b"\r\n",b"\n")
        print(file,"LF-SHA256",hashlib.sha256(data).hexdigest())
        return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    table = rows("results/per_event_table.csv")
    manifest = rows("metadata/download_manifest.csv")
    sites = {r["obs_code"]:r["sha256"] for r in manifest if r["orientation"]=="XYZF"}
    rows4 = [table[0],min(table,key=lambda r:int(r["sub_min_active_stations"])),
             max(table,key=lambda r:float(r["sub_D_post_+5_+15"])),table[-1]]
    check(len(table)==488 and len(sites)==24 and len({r["event_id"] for r in rows4})==4,
          "unexpected archive")
    print("selected",[r["event_id"] for r in rows4])
    return rows4,sites


def read_archive(archive,rows,sites):
    # Four events plus their controls, 101 minutes each [-85,15] including
    # the sample needed for the first backward difference.
    stamps = {}
    centers = []
    for row in rows:
        for name in ("onset_utc_str","control_utc"):
            t = datetime.strptime(row[name],"%Y-%m-%dT%H:%M:%SZ")
            for lag in range(-85,16):
                key=(t+timedelta(minutes=lag)).strftime("%Y-%m-%d %H:%M:%S").encode()
                stamps[key]=(len(centers),lag+85)
            centers.append(int((t-datetime(2022,1,1)).total_seconds()/60))
    check(len(stamps)==808,"overlapping sample times")
    months = sorted({x[:7].decode() for x in stamps})
    with np.load(archive/"processed/wdc_2022_minute_H.npz",allow_pickle=False) as z:
        codes = list(map(str,z["station_codes"]))
        check(set(codes)==set(sites) and len(codes)==24,"station codes")
        check(str(z["start_utc"]).startswith("2022-01-01T00:00:00"),"start UTC")
        h = z["H"]
        check(h.shape==(525600,24) and h.dtype==np.float32,"grid")
        stored = np.stack([h[i-85:i+16] for i in centers])
        del h
    result = np.full((8,101,24),np.nan,dtype="<f4")
    found = 0
    for j,code in enumerate(codes):
        file = archive/"raw_wdc"/(code.lower()+"_2022_xyzf.zip")
        check(hashlib.sha256(file.read_bytes()).hexdigest()==sites[code],"source digest "+code)
        seen = set()
        with zipfile.ZipFile(file) as z:
            for month in months:
                members = [n for n in z.namelist() if n.lower().endswith(month+".csv")]
                check(len(members)<=1,"ambiguous month")
                for member in members:
                    records = (line.strip() for line in z.read(member).splitlines() if not line.startswith(b"#"))
                    header = next(records).split(b",")
                    check(header[-1]==b"datetime","timestamp field")
                    for line in records:
                        idx = stamps.get(line.rsplit(b",",1)[-1])
                        if idx is None:
                            continue
                        check(idx not in seen,"duplicate station minute")
                        seen.add(idx)
                        fields = line.split(b",")
                        try:
                            x,y = (float(fields[header.index(k)]) for k in (b"X",b"Y"))
                        except ValueError:
                            continue
                        if abs(x)<99990 and abs(y)<99990:
                            result[idx+(j,)] = math.hypot(x,y)
        found += len(seen)
    check(np.array_equal(stored,result,equal_nan=True),"raw versus processed H")
    print("verified 24 ZIP digests, expected slots",result.size,"rows",found,
          "finite H",int(np.isfinite(result).sum()),"float32 H and missing-value masks agree")
    return result


def replay(fn,rows,blocks):
    print("sample shape",blocks.shape,"SHA256",hashlib.sha256(blocks.tobytes()).hexdigest())
    check(blocks.shape==(8,101,24),"window shape")
    tested = 0
    for signal in ("H","dH"):
        a = Audit(fn)
        for k,row in enumerate(rows):
            means = {}
            for side,prefix in enumerate(("sub","ctrl")):
                h = blocks[2*k+side].astype(np.float64)
                x = h[1:] if signal=="H" else h[1:]-h[:-1]
                for label,lo,hi in BANDS:
                    vals = [a.one(x[lag+55:lag+85]) for lag in range(lo,hi+1)]
                    check(all(map(math.isfinite,vals)),"masked sample window")
                    est = math.fsum(vals)/len(vals)
                    if signal=="dH":
                        check(abs(est-float(row[prefix+"_D_"+label]))<=5.00001e-7,
                              row["event_id"]+" "+prefix+" "+label)
                        est = round(est,6)  # archived dH contrasts use rounded components
                        tested += 1
                    means[prefix,label.split("_")[0]] = est
            for band in ("pre","post"):
                diff = ((means["sub",band]-means["sub","base"])-
                        (means["ctrl",band]-means["ctrl","base"]))
                col = "DiD_"+band+("_levelH" if signal=="H" else "")
                check(abs(diff-float(row[col]))<=5.00001e-7,row["event_id"]+" "+col)
                tested += 1
        a.report(signal)
    print("matched published cells (six decimals)",tested)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path(__file__).resolve().parents[1]/"substorm")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--archive",type=Path,help="approved raw_wdc and processed parent")
    g.add_argument("--stdin-sha256",help="optional digest for same authorized 8x101x24 little-endian float32 H stream")
    args = p.parse_args()
    build = getattr(np.__config__,"CONFIG",{}).get("Build Dependencies",{}).get("blas",{})
    print(platform.system(),platform.machine(),platform.python_version(),"NumPy",np.__version__,
          "BLAS",build.get("name","unknown"))
    code = args.source/"src/03_network_analysis.py"
    print(code.name,"LF-SHA256",hashlib.sha256(code.read_bytes().replace(b"\r\n",b"\n")).hexdigest())
    fn = load(args.source)
    trigger()
    synthetic(fn)
    if args.archive or args.stdin_sha256:
        rows,sites = selection(args.source)
        if args.archive:
            blocks = read_archive(args.archive,rows,sites)
        else:
            raw = sys.stdin.buffer.read(8*101*24*4+1)
            check(hashlib.sha256(raw).hexdigest()==args.stdin_sha256,"input digest")
            blocks = np.frombuffer(raw,dtype="<f4").reshape(8,101,24)
        replay(fn,rows,blocks)
    else:
        print("SKIP archival windows: no approved input provided")
    print("PASS numerical comparisons. Warning counts reported separately.")


if __name__=="__main__":
    main()

