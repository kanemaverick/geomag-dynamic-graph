#!/usr/bin/env python3
"""One S2 snapshot. No field intensities or time series leave this process."""
import argparse
import csv
import itertools
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
S2="2024-05-10 18:00:00+00:00"
COLS="code_i code_j n_common r_full r_drop_last".split()


def require(b,why):
    if not b:
        raise ValueError(why)


def corr(x,y,nmin):
    xy=[(float(a),float(b)) for a,b in zip(x,y) if math.isfinite(a) and math.isfinite(b)]
    n=len(xy)
    require(n>=nmin,"not enough valid samples")
    a,b=zip(*xy)
    u=[t-math.fsum(a)/n for t in a]
    v=[t-math.fsum(b)/n for t in b]
    p,q=[math.fsum(i*i for i in z) for z in (u,v)]
    require(min(p,q)>1e-12*n,"degenerate variance")
    return n,math.fsum(i*j for i,j in zip(u,v))/math.sqrt(p*q)


def compute(file):
    import numpy as np
    with np.load(file,allow_pickle=False) as z:
        idx,=np.flatnonzero(z["time"]==np.datetime64("2024-05-10T17","h"))
        labels=z["time"][idx-12:idx+1]
        require(np.all(np.diff(labels)==np.timedelta64(1,"h")),"non-hourly grid")
        codes=z["codes"].tolist()
        field=z["B"][idx-12:idx+1,:,:2].astype(float,copy=True)
    d=np.diff(np.hypot(field[:,:,0],field[:,:,1]),axis=0)
    active=np.flatnonzero(np.isfinite(d).sum(axis=0)>=10)
    require(np.nanargmax(np.nanmedian(abs(d),axis=1))==11,"peak is not the final sample")
    for i,j in itertools.combinations(active,2):
        n,r=corr(d[:,i],d[:,j],10)
        _,less=corr(d[:-1,i],d[:-1,j],9)
        yield dict(zip(COLS,[codes[i],codes[j],n,r,less]))


def verify(rows,root):
    def read(rel):
        with (root/"physics"/rel).open(encoding="utf-8",newline="") as f:
            return [a for a in csv.DictReader(f) if a["snapshot_id"]=="S2" and a["time_end_utc"]==S2]
    lat={x["code"]:abs(float(x["mlat"])) for x in read("snapshot_nodes.csv") if x["is_active"]=="True"}
    pairs={(r["code_i"],r["code_j"]):r for r in rows}
    require(len(lat)==43 and len(rows)==903 and set(pairs)==set(itertools.combinations(sorted(lat),2)),"coverage")
    require(all(10<=int(r["n_common"])<=12 for r in rows),"common count")
    cross={ij for ij in pairs if min(map(lat.get,ij))<40 and max(map(lat.get,ij))>=60}
    old={(r["code_u"],r["code_v"]):float(r["pearson_r"]) for r in read("snapshot_edges.csv")}
    ref={x["variant"]:x for x in read("station_influence/s1_s4_lrv_l1o_polarity.csv")}
    for key,tag in (("r_full","original_12h_raw"),("r_drop_last","l1o_11h_min9_raw")):
        r={ij:float(row[key]) for ij,row in pairs.items()}
        require(all(abs(v)<=1.0000000001 for v in r.values()),"bad correlation")
        pos={k for k in r if r[k]>=.7}
        neg={k for k in r if r[k]<=-.7}
        obs=[len(r),len(pos),len(neg),len(cross),len(cross&pos),len(cross&neg)]
        cols=["n_possible_edges","n_edges_pos_t70","n_edges_neg_t70","n_possible_hl",
              "n_edges_hl_pos_t70","n_edges_hl_neg_t70"]
        require(obs==[int(ref[tag][c]) for c in cols],"polarity summary "+tag)
        print("PASS",key,"pairs,positive,negative,HL,HL+,HL-",*obs)
        if key=="r_full":
            require(pos==old.keys() and all("LRV" in k for k in pos&cross),"positive edge identities")
            diff=max(abs(old[k]-r[k]) for k in pos)
            require(diff<1e-10,"positive r")
            print("PASS full positive edges max_abs_dr",format(diff,".3g"))
    print("Sources physics/snapshot_{nodes,edges}.csv, physics/station_influence/s1_s4_lrv_l1o_polarity.csv")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HERE.parent)
    p.add_argument("--qc",type=Path)
    p.add_argument("--write",type=Path,help="new CSV, requires --qc")
    args=p.parse_args()
    dst=args.root/"audit/s2_signed.csv"
    if args.qc:
        rows=list(compute(args.qc))
        verify(rows,args.root)
        print("Recomputed from hourly_qc.npz at",S2)
        if args.write:
            with args.write.open("x",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=COLS,lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            return
    elif args.write:
        p.error("--write requires --qc")
    with dst.open(encoding="utf-8",newline="") as f:
        stored=list(csv.DictReader(f))
    if args.qc:
        require(len(rows)==len(stored) and all(
            all(str(u[c])==v[c] for c in COLS[:3]) and all(abs(u[c]-float(v[c]))<1e-10 for c in COLS[3:])
            for u,v in zip(rows,stored)),"signed table mismatch")
        print("PASS 903 pairs, both correlations")
    else:
        verify(stored,args.root)


if __name__=="__main__":
    main()

