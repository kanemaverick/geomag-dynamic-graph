"""Read the frozen NASA files and compare with Kyoto best-available WDC/E02 records."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

import argparse
import csv
import json
import platform
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
from acquire import ROOT, RAW, OUT, expected, require, sha

YEARS=tuple(range(1997,2009))
INDEX={"AE":(42,9999), "AL":(53,99999), "AU":(54,99999)}
WIDTHS=[4,4,3,5,3,3,4,4]+[6]*14+[9]+[6]*6+[9]+[6]*5+[7,7,6,3,4,6,5,10]+[9]*5+[3,4,6,6,6,6,5]
OFF=np.cumsum([0]+WIDTHS)
PERIODS={"test_2006_2008":(2006,2008),"all_1997_2008":(1997,2008),
         "train_1997_2004":(1997,2004),"validation_2005":(2005,2005)}
KY_FILL=99999


def save_table(filename,rows):
    require(len(rows)>0,filename+" empty")
    with (OUT/filename).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def exact_round(total,count):
    """Integer arithmetic, nearest, half away from zero. No floating point ties."""
    return np.where(count>0,np.sign(total)*((2*np.abs(total)+count)//(2*np.maximum(1,count))),KY_FILL)


def nasa(path,year,digest):
    require(sha(path)==digest, f"{year} frozen OMNI SHA256")
    n=expected(year)
    out={k:np.full(n,np.nan) for k in INDEX}
    with path.open("r",encoding="ascii") as f:
        for i,row in enumerate(f):
            line=row.rstrip("\r\n")
            parts=line.split()
            require(i<n and len(line)==327 and len(parts)==55,"OMNI shape")
            require(tuple(map(int,parts[:3]))==(year,i//24+1,i%24),"OMNI timestamp")
            for k,(col,fill) in INDEX.items():
                v=int(line[OFF[col-1]:OFF[col]])
                require(v==int(parts[col-1]),"OMNI split vs fixed-width")
                if v!=fill:
                    out[k][i]=v
    require(i+1==n,"OMNI year length")
    return out


def check_wdc(row,stamp,symbol):
    require(len(row)==400 and row[:12]==b"AEALAOAU    ","Kyoto fixed width")
    require(row[12:18]==stamp[:6] and row[19:21]==stamp[6:],"Kyoto date or hour")
    require(row[18:19]==symbol[1:2] and row[21:24]==symbol+b" ","Kyoto index ID")
    edition=row[24:34].strip().decode("ascii")
    require(edition in {"PRVAE/E02","KYOTO/E02","QUICKLK"},"unknown Kyoto edition")
    return edition


def kyoto(path,year,digest):
    require(sha(path)==digest,f"{year} Kyoto SHA256")
    n=expected(year)
    codes=[(datetime(year,1,1)+timedelta(hours=i)).strftime("%y%m%d%H").encode() for i in range(n)]
    counts={k:0 for k in ["AE","AL","AU","AO"]}
    labels={k:Counter() for k in counts}
    payload={k:[] for k in INDEX}
    # Decode the index label in every line. The source groups by element, not by time.
    with path.open("rb") as f:
        for line in f:
            row=line.rstrip(b"\r\n")
            key=row[21:23].decode("ascii")
            require(key in counts and counts[key]<n,"Kyoto invalid/extra element")
            edition=check_wdc(row,codes[counts[key]],key.encode())
            counts[key]+=1
            labels[key][edition]+=1
            if key in payload:
                payload[key].append(row[34:])
    require(all(v==n for v in counts.values()),"Kyoto absent records")
    data={}
    for k,blocks in payload.items():
        values=np.frombuffer(b"".join(blocks),dtype="S6").astype(np.int64).reshape(n,61)
        require(not np.isin(values,[88888,88889]).any(),"unexpected unreported Kyoto element")
        minutes=values[:,:60]
        hourly=values[:,60]
        good=minutes!=KY_FILL
        count=good.sum(1)
        total=np.where(good,minutes,0).sum(1)
        rounded=exact_round(total,count)
        mean=np.divide(total,count,out=np.full(n,np.nan),where=count>0)
        data[k]=dict(wdc=np.where(hourly==KY_FILL,np.nan,hourly),
                     recalc=np.where(rounded==KY_FILL,np.nan,rounded),
                     count=count,mean=mean,
                     ties=(count>0)&((2*np.abs(total))%(2*np.maximum(count,1))==count))
    return data,labels


def diff_metrics(a,b):
    both=np.isfinite(a)&np.isfinite(b)
    diff=a[both]-b[both]
    absd=np.abs(diff)
    require(len(diff)>0,"no comparable hours")
    return dict(compared=len(diff),exact=int((diff==0).sum()),unequal=int((diff!=0).sum()),
                omni_minus_kyoto_p1=int((diff==1).sum()),omni_minus_kyoto_m1=int((diff==-1).sum()),
                abs_gt_1=int((absd>1).sum()),max_abs_nT=float(absd.max()),mae_nT=float(absd.mean()),
                mean_signed_nT=float(diff.mean()),rmse_nT=float(np.sqrt(np.mean(diff**2))))


def stats(label,k,record):
    a=record["omni"]
    b=record["wdc"]
    c=record["recalc"]
    counts=record["count"]
    ties=record["ties"]
    mean=record["mean"]
    same=np.isfinite(b)&np.isfinite(c)
    both=np.isfinite(a)&np.isfinite(mean)
    return dict(period=label,index=k,hours=len(a),omni_missing=int(np.isnan(a).sum()),
                kyoto_hour_missing=int(np.isnan(b).sum()),kyoto_minute_missing=int((60-counts).sum()),
                hours_lt60=int((counts<60).sum()),hours_empty=int((counts==0).sum()),
                **diff_metrics(a,b),
                recalc_missing_mismatch=int((np.isnan(b)!=np.isnan(c)).sum()),
                recalc_hour_diff=int((c[same]!=b[same]).sum()),
                half_ties=int(ties.sum()),half_ties_mismatched=int((ties&same&(b!=c)).sum()),
                differs_from_even=int((np.rint(mean[same])!=b[same]).sum()),
                max_abs_vs_unrounded_nT=float(np.max(np.abs(a[both]-mean[both]))),
                abs_gt1_vs_unrounded=int((np.abs(a[both]-mean[both])>1).sum()))


def combine(records,years,k):
    return {key:np.concatenate([records[y][k][key] for y in years]) for key in records[years[0]][k]}


def shifts(label,k,record):
    # The 0 alignment is fixed by the documented hour labels. Neighbors are diagnostics only.
    a=record["omni"]
    b=record["wdc"]
    result=[]
    for delta in (-1,0,1):
        i=np.arange(max(0,-delta),min(len(a),len(a)-delta))
        r=diff_metrics(a[i],b[i+delta])
        result.append(dict(period=label,index=k,kyoto_offset_h=delta,
                           **{f:r[f] for f in ("compared","exact","abs_gt_1","mae_nT","max_abs_nT")}))
    return result


def audit(years,preview=False):
    frozen=json.loads((ROOT/"frozen.json").read_text())
    kd={x["name"]:x for x in json.loads((OUT/"kyoto_sources.json").read_text())}
    nasa_hash={x["file"]:x["sha256"] for x in frozen["files"]}
    polar=Path("processed/polar.npz")
    require(sha(polar)==frozen["polar_sha256"],"frozen NPZ hash mismatch")
    with np.load(polar,allow_pickle=False) as d:
        times=d["time"]
        require(times.dtype==np.dtype("datetime64[h]") and np.array_equal(
            times,np.arange("1997-01-01T00","2009-01-01T00",dtype="datetime64[h]")), "frozen NPZ time")
        archived={k:d[k.lower()] for k in INDEX}
    records,annual,monthly,versions={},[],[],[]
    for year in years:
        filename=f"omni2_{year}.dat"
        omni=nasa(Path("raw/omni")/filename,year,nasa_hash[filename])
        name=f"kyoto_{year}.wdc"
        data,ed=kyoto(RAW/name,year,kd[name]["sha256"])
        sel=times.astype("datetime64[Y]")==np.datetime64(str(year))
        month=times[sel].astype("datetime64[M]").astype(int)%12+1
        for k,counter in ed.items():
            for edition,n in sorted(counter.items()):
                versions.append(dict(year=year,index=k,edition=edition,hours=n))
        for k,series in data.items():
            require(np.array_equal(archived[k][sel],omni[k],equal_nan=True),"OMNI raw/NPZ mismatch")
            series["omni"]=omni[k]
            annual.append(stats(str(year),k,series))
            for m in range(1,13):
                monthly.append(stats(f"{year}-{m:02d}",k,{v:x[month==m] for v,x in series.items()}))
        records[year]=data
        print(year,annual[-3],flush=True)
    total,lag=[],[]
    for name,(first,last) in PERIODS.items():
        span=list(range(first,last+1))
        if set(span)<=set(years):
            for k in INDEX:
                merged=combine(records,span,k)
                total.append(stats(name,k,merged))
                lag.extend(shifts(name,k,merged))
    if preview:
        print("preview",total[:1],flush=True)
        return
    for fn,rows in (("comparison.csv",total),("yearly.csv",annual),("monthly.csv",monthly),
                    ("edition_counts.csv",versions),("alignment.csv",lag)):
        save_table(fn,rows)
    metadata=dict(finished_utc=datetime.now(timezone.utc).isoformat(),years=years,
                  polar_sha256=frozen["polar_sha256"],annual_omni_sha256_checked=len(years),
                  npz_matches_omni=True,python=platform.python_version(),numpy=np.__version__,
                  hapi_info={})
    for key in ("min_ae","hour_ae","min_ae_final"):
        info=RAW/(key+".info")
        require(sha(info)==kd[info.name]["sha256"],"metadata hash")
        info=json.loads(info.read_bytes())
        metadata["hapi_info"][key]={f:info.get(f) for f in
            ["HAPI","title","startDate","stopDate","cadence","timeStampLocation","maxRequestDuration","modificationDate","resourceID"]}
        metadata["hapi_info"][key]["versionCode"] = next(
            (p for p in info["parameters"] if p["name"]=="versionCode"),None)
    (OUT/"audit.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("PASS: input hashes, time axes and frozen OMNI2 values verified. See comparison.csv for discrepancies.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    audit((2006,2007,2008) if args.preview else YEARS,args.preview)
