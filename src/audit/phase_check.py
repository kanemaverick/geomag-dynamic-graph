#!/usr/bin/env python3
"""Cross-check phase controls, UTC boundaries and paired contrasts from 12 shift counts."""
from datetime import datetime,timedelta,timezone
from fractions import Fraction
from pathlib import Path
import csv
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ORIGIN=datetime(2012,1,1,tzinfo=timezone.utc)
FAR=range(-24,-14)
NEAR=range(-3,0)


def read(name):
    with (BASE/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def check(v,why):
    if not v:
        raise ValueError(why)


def check_time(s,i):
    check(datetime.fromisoformat(s.replace("Z","+00:00"))==ORIGIN+timedelta(hours=i),"UTC")


def main():
    anchors={}
    for name,tag in (("quiet",""),("at_risk","at_risk_")):
        pairs=read("physics/controls_"+tag+"dst50_nonoverlap.csv")
        check(len(pairs)==49,"pair count")
        for a in pairs:
            j=int(a["event_id"])
            e=int(a["event_t_idx"])
            check_time(a["event_time_start_utc"],e)
            check(a["matched"]=="True" and anchors.setdefault((j,"event"),e)==e,"control identity")
            anchors[j,name]=int(a["control_t_idx"])
            check_time(a["control_time_start_utc"],anchors[j,name])
    rows=read("phase/raw_counts.csv")
    sig={}
    for r in rows:
        j,g,k=int(r["event_id"]),r["group"],int(r["lag_h"])
        anchor=anchors[j,g]
        t=anchor+k
        check(anchors[j,"event"]==int(r["event_t_idx"]) and int(r["t_idx"])==t and
              int(r["anchor_t_idx"])==anchor and (j,g,k) not in sig,"anchor")
        check_time(r["time_start_utc"],t)
        check_time(r["time_end_utc"],t+1)
        n=int(r["n_complete"])
        den=int(r["pairs"])
        x=[int(r[f"edges_shift_{h:02d}"]) for h in range(12)]
        check(n*(n-1)//2==den>0 and all(0<=a<=den for a in x),"shift pair denominator")
        sig[j,g,k]=Fraction(12*x[0]-sum(x),12*den)
    js=sorted(j for j,g in anchors if g=="event")
    check(len(js)==49 and len(rows)==49*3*13,"support")
    def change(j,g):
        return sum(sig[j,g,k] for k in NEAR)/3-sum(sig[j,g,k] for k in FAR)/10
    draws=np.random.default_rng(20261223).integers(49,size=(10000,49))
    for name in ("quiet","at_risk"):
        contrast=np.array([float(change(j,"event")-change(j,name)) for j in js])
        got=[contrast.mean(),*np.quantile(contrast[draws].mean(1),[.025,.975])]
        row,=(a for a in read("phase/summary.csv") if a["metric"]=="D0_minus_E" and a["effect"]=="event_minus_"+name)
        check(np.allclose(got,[float(row[k]) for k in ("change","ci95_low","ci95_high")],rtol=0,atol=2e-14),"paired phase effect")
        print("PASS event minus",name,"D0-E %.9f [%.9f, %.9f]"%tuple(got))
    print("Source phase/raw_counts and summary, physics controls. Original nonoverlapping IDs preserved.")


if __name__=="__main__":
    main()
