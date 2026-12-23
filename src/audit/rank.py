#!/usr/bin/env python3
"""S2, 2024-05-10 18Z. Only a,b and summaries leave the optional QC pass."""
import argparse
import csv
from itertools import combinations, combinations_with_replacement
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
STAMP="2024-05-10 18:00:00+00:00"
BANDS=("low_lt40","mid_40_60","high_ge60")
TH=.7


def check(ok,key):
    if not ok:
        raise ValueError(key)


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def stations():
    result={}
    for r in read(HERE.parent/"physics/snapshot_nodes.csv"):
        if r["snapshot_id"]=="S2" and r["is_active"]=="True":
            m=abs(float(r["mlat"]))
            band=BANDS[int(m>=40)+int(m>=60)]
            check(r["time_end_utc"]==STAMP and band==r["mlat_band"],"time or latitude")
            check(r["code"] not in result,"duplicate station")
            result[r["code"]]=band
    check(len(result)==43,"station count")
    return result


def factors(qc,bands):
    with np.load(qc,allow_pickle=False) as f:
        time=f["time"]
        idx,=np.flatnonzero(time==np.datetime64("2024-05-10T17","h"))
        check(np.all(time[idx-12:idx+1]==np.datetime64("2024-05-10T05","h")+np.arange(13)),"UTC")
        codes=f["codes"].tolist()
        xy=f["B"][idx-12:idx+1,:,:2].astype(float,copy=True)
    delta=np.diff(np.hypot(xy[:,:,0],xy[:,:,1]),axis=0)
    active={codes[i] for i,n in enumerate(np.isfinite(delta).sum(axis=0)) if n>=10}
    check(active==set(bands),"active codes")
    out=[]
    for code in sorted(bands):
        x=delta[:,codes.index(code)].tolist()
        check(len(x)==12 and all(map(math.isfinite,x)),code+" incomplete")
        m=math.fsum(x[:11])/11
        ss=math.fsum((v-m)**2 for v in x[:11])
        check(ss>0,code+" zero variance")
        u=math.sqrt(11/12)*(x[-1]-m)/math.sqrt(ss)
        a=1/math.hypot(1,u)
        b=u*a
        out.append(dict(code=code,mlat_band=bands[code],n_old=11,n_full=12,a=a,b=b,b2=b*b))
    return out


def edge(x):
    return int(x>=TH)-int(x<=-TH)


def ratio(n,d):
    return n/d if d else ""


def stats(pairs):
    out=[]
    regions=[("all",pairs)]
    for l,h in combinations_with_replacement(BANDS,2):
        regions.append((l.split("_")[0]+"_"+h.split("_")[0],
                        [v for v in pairs if v[0]=={l,h}]))
    check(sum(len(p) for _,p in regions[1:])==len(pairs),"regional coverage")
    for region,part in regions:
        obs=[(edge(x),edge(y),edge(z)) for _,x,y,z in part]
        for s,name in [(1,"positive"),(-1,"negative"),(None,"both")]:
            def hit(v):
                return v!=0 if s is None else s==v
            old=sum(hit(x) for x,_,_ in obs)
            now=sum(hit(y) for _,y,_ in obs)
            keep=sum(hit(y) and x==y for x,y,_ in obs)
            new=now-keep
            alone=sum(hit(z) for _,_,z in obs)
            joint=sum(hit(y) and y!=x and y==z for x,y,z in obs)
            out.append(dict(region=region,polarity=name,pairs=len(part),
                same_sign=sum(np.sign(x)==np.sign(y) for _,x,y,z in part),
                same_signed_class=sum(x==y for x,y,z in obs),
                old=old,full=now,retained=keep,lost=old-keep,new=new,
                strong_reversals=sum(hit(y) and x==-y for x,y,z in obs),
                rank1_strong=alone,new_same_rank1=joint,share_of_new=ratio(joint,new),
                share_of_rank1=ratio(joint,alone),retention=ratio(keep,old)))
    return out


def verify(rows,bands):
    codes=sorted(bands)
    check([r["code"] for r in rows]==codes,"codes")
    ab={}
    for r in rows:
        c=r["code"]
        a,b,b2=[float(r[k]) for k in ("a","b","b2")]
        check(r["mlat_band"]==bands[c] and (int(r["n_old"]),int(r["n_full"]))==(11,12),c)
        check(0<a<=1 and abs(a*a+b*b-1)<1e-13 and abs(b*b-b2)<1e-13,c+" identity")
        ab[c]=a,b
    old=np.eye(len(rows))
    full=old.copy()
    samples=read(HERE/"s2_signed.csv")
    check(len(samples)==903,"pair count")
    pairs=[]
    errors=[]
    for (i,j),r in zip(combinations(range(len(rows)),2),samples):
        c,d=codes[i],codes[j]
        check((r["code_i"],r["code_j"],int(r["n_common"]))==(c,d,12),"common support")
        x,y=float(r["r_drop_last"]),float(r["r_full"])
        a,b=ab[c]
        e,f=ab[d]
        z=b*f
        pred=a*e*x+z
        check(abs(y-pred)<1e-12 and np.sign(y)==np.sign(pred) and edge(y)==edge(pred),c+d)
        old[i,j]=old[j,i]=x
        full[i,j]=full[j,i]=y
        errors.append(abs(y-pred))
        pairs.append(({bands[c],bands[d]},x,y,z))
    print("PASS 43 station identities and 903 pair updates, sign & signed class, max abs error %.3g"%max(errors))
    print("Source audit/s2_signed.csv, audit/s2_factors.csv, physics/snapshot_nodes.csv")
    spectra=[]
    for m,n in [(old,11),(full,12)]:
        ev=np.linalg.eigvalsh(m)
        tr=np.trace(m)
        check(ev.min()>-1e-11 and (ev>1e-11).sum()<=n-1,"spectrum")
        spectra.append(dict(n_samples=n,n_stations=len(m),trace=float(tr),lambda_1=float(ev[-1]),
            first_share=float(ev[-1]/tr),effective_dim=float(tr**2/np.sum(m*m))))
        print("R",n,"first_share %.8f effective_dim %.8f"%(spectra[-1]["first_share"],spectra[-1]["effective_dim"]))
    summary=stats(pairs)
    for r in summary:
        if r["region"] in ("all","low_high"):
            print(r["region"],r["polarity"],"old/full/retained/new/rank1/joint",
                  *(r[k] for k in ("old","full","retained","new","rank1_strong","new_same_rank1")))
    return summary,spectra


def output(name,rows,write):
    if write:
        with (write/name).open("x",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        return
    published=read(HERE/name)
    check(len(published)==len(rows),name)
    for r,s in zip(rows,published):
        check(list(r)==list(s),name)
        for k,v in r.items():
            check(abs(v-float(s[k]))<1e-12 if isinstance(v,float) else str(v)==s[k],name+" "+k)
    print("PASS",name,len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qc",type=Path,help="authorized hourly_qc.npz")
    p.add_argument("--write",type=Path,help="new output directory, requires --qc")
    opt=p.parse_args()
    if opt.write and not opt.qc:
        p.error("--write requires --qc")
    b=stations()
    f=factors(opt.qc,b) if opt.qc else read(HERE/"s2_factors.csv")
    if opt.qc:
        print("Source hourly_qc.npz, 13 consecutive UTC labels 05..17, 12 differences ending 18Z")
    summary,spectra=verify(f,b)
    if opt.write:
        opt.write.mkdir()
    if opt.qc:
        output("s2_factors.csv",f,opt.write)
    output("s2_partition.csv",summary,opt.write)
    output("s2_spectrum.csv",spectra,opt.write)
