#!/usr/bin/env python3
"""S6c. Pair jump and model releases at UTC hour ends, not input labels."""
import argparse
import csv
import gzip
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
TEST="test_2023_2024"
H=timedelta(hours=1)
KEY="gnn_dynamic_obs"
MODELS=(KEY,"gnn_identity","gnn_static_geo","gnn_dynamic_perm","nograph_station_gru",
        "mlp_dst_sw","obrien_mcpherron_2000","ridge_dst_sw","persistence")


def check(ok,why):
    if not ok:
        raise ValueError(why)


def utc(s):
    t=datetime.fromisoformat(s.replace("Z","+00:00"))
    if t.tzinfo is None:
        t=t.replace(tzinfo=timezone.utc)
    check(t.utcoffset()==timedelta() and (t.minute,t.second,t.microsecond)==(0,0,0),"UTC hour")
    return t


def stamp(t):
    return t.strftime("%Y-%m-%dT%H:00:00Z") if t else ""


def rows(name):
    p=HERE.parent/name
    with (gzip.open if name.endswith(".gz") else open)(p,"rt",encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def protocol(r):
    return r["protocol"]=="cooldown3" and r["threshold_nT"]=="-50"


def keyed(seq):
    items=list(seq)
    d={utc(r["event_end_utc"]):r for r in items}
    check(len(d)==len(items)==50,"distinct event hours")
    for t,r in d.items():
        check(t==utc(r["event_start_utc"])+H,"event boundary")
    return d


def compare():
    J=keyed(r for r in rows("jumps/events.csv") if r["split"]==TEST)
    L=keyed(r for r in rows("lead/lead_events.csv") if protocol(r))
    check(J.keys()==L.keys(),"UTC event set")
    event_by_release={end-h*H:end for end in J for h in (1,2,3)}
    check(len(event_by_release)==150,"overlapping target hours")
    issued={m:set() for m in ("jump",*MODELS)}
    eligible={}
    for r in rows("lead/cooldown_hours.csv.gz"):
        if not protocol(r):
            continue
        t=utc(r["release_utc"])
        check(t==utc(r["input_start_utc"])+H and t not in eligible,"lead release")
        eligible[t]=int(r["crossing_next_3h"])
        check(eligible[t]==int(t in event_by_release),"3-hour label")
        for m in MODELS:
            check(r[m] in ("0","1"),"nonbinary alarm")
            if int(r[m]):
                issued[m].add(t)
    check(len(eligible)==15070 and sum(eligible.values())==149,"eligible and positive hours")
    cutoff,=(float(r["threshold"]) for r in rows("jumps/thresholds.csv") if r["signal"]=="jump")
    seen=set()
    last=None
    for r in rows("window/eligible.csv.gz"):
        t=utc(r["release_utc"])
        check(t not in seen and t in eligible and utc(r["time_start_utc"])+H==t,"common support")
        seen.add(t)
        status="below"
        if float(r["J"])>=cutoff:
            if last is None or t-last>=3*H:
                issued["jump"].add(t)
                last=t
                status="hit" if eligible[t] else "false_alarm"
            else:
                status="cooldown"
        check(r["status"]==status,"jump gate")
    check(seen==eligible.keys(),"eligible hour intersection")
    times=[r for r in rows("jumps/alerts.csv") if r["split"]==TEST and r["signal"]=="jump"]
    check(len(times)==len(issued["jump"]) and {utc(r["release_utc"]) for r in times}==issued["jump"],"jump releases")
    for r in times:
        t=utc(r["release_utc"])
        check(r["event_end_utc"]==stamp(event_by_release.get(t)) and
              r["outcome"]==("hit" if eligible[t] else "false_alarm"),"jump ledger")
    ledger=[r for r in rows("lead/ledger.csv") if protocol(r) and r["record_type"].startswith("ALERT_")]
    for m in MODELS:
        alarms=[r for r in ledger if r["model"]==m]
        check(len(alarms)==len(issued[m]),"lead alert count")
        check({utc(r["alert_start_utc"])+H for r in alarms}==issued[m],"lead release ledger")
        for r in alarms:
            t=utc(r["alert_start_utc"])+H
            target=utc(r["event_time_utc"])+H if r["event_time_utc"] else None
            check(target==event_by_release.get(t),"lead ledger event end")
    for m,s in issued.items():
        a=sorted(s)
        check(all(y-x>=3*H for x,y in zip(a,a[1:])),"cooldown "+m)
    details=[]
    for k,t in enumerate(sorted(J),1):
        a,b=J[t],L[t]
        check(int(a["event_id"])==int(b["event_id"])==k,"event id")
        for h in (1,2,3):
            check(int(a["eligible_m"+str(h)])==int(t-h*H in eligible),"jump eligibility")
        v={}
        for m in issued:
            matches=[h for h in (1,2,3) if t-h*H in issued[m]]
            raw=a["jump_lead_end_h"] if m=="jump" else b[m]
            check(matches==([int(raw)] if raw else []),"hit and lead "+m)
            v[m]=matches[0] if matches else None
        j=v["jump"]
        check(a["jump_outcome"]==("hit" if j else "miss") and
              a["jump_release_utc"]==stamp(t-j*H if j else None) and
              a["jump_lead_start_h"]==(str(j-1) if j else ""),"jump event timing")
        d=dict(event_id=k,event_start_utc=stamp(t-H),event_end_utc=stamp(t),threshold_nT=-50,protocol="cooldown3",
               jump_release_utc=a["jump_release_utc"],jump_L_end_h=j)
        for m in MODELS:
            h=v[m]
            d[m+"_release_utc"]=stamp(t-h*H if h else None)
            d[m+"_L_end_h"]=h
            d[m+"_jump_minus_model_h"]=j-h if j and h else None
        details.append(d)
    out=[]
    for m in MODELS:
        pairs=[(d["jump_L_end_h"],d[m+"_L_end_h"]) for d in details]
        overlap=[x-y for x,y in pairs if x and y]
        nj=sum(bool(x) for x,y in pairs)
        nm=sum(bool(y) for x,y in pairs)
        n=len(overlap)
        c=Counter(overlap)
        same=issued["jump"]&issued[m]
        check(sum(eligible[t] for t in same)==c[0],"matched simultaneous issues")
        out.append(dict(model=m,threshold_nT=-50,protocol="cooldown3",events=len(pairs),
                  eligible_hours=len(eligible),jump_issued=len(issued["jump"]),model_issued=len(issued[m]),
                  same_release_hour=len(same),same_release_false=len(same)-c[0],
                  jump_hits=nj,model_hits=nm,both=n,jump_only=nj-n,model_only=nm-n,
                  neither=len(pairs)-nj-nm+n,jump_earlier=c[1]+c[2],same_lead=c[0],model_earlier=c[-1]+c[-2],
                  delta_m2=c[-2],delta_m1=c[-1],delta_0=c[0],delta_p1=c[1],delta_p2=c[2],
                  mean_jump_minus_model_h=format(sum(overlap)/n,".12g") if n else None,
                  jump_pre_start=sum(bool(x and x>=2) for x,y in pairs),
                  model_pre_start=sum(bool(y and y>=2) for x,y in pairs),
                  both_pre_start=sum(bool(x and y and min(x,y)>=2) for x,y in pairs)))
    return out,details


def result(name,items,write):
    p=HERE/name
    if write:
        with p.open("x",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(items)
    else:
        expected=[{k:("" if v is None else str(v)) for k,v in row.items()} for row in items]
        check(list(rows("audit/"+name))==expected,name)
    print("PASS",name,len(items))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true",help="create new CSVs only")
    args=ap.parse_args()
    summary,details=compare()
    result("s6c.csv",summary,args.write)
    result("s6c_events.csv",details,args.write)
    print("Sources jumps/events,alerts,thresholds; lead/lead_events,ledger,cooldown_hours; window/eligible")
    for k,v in summary[0].items():
        print(k,v)
