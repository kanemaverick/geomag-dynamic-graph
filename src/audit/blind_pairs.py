"""Replay post-hoc event comparisons under the shared forecast-only rule, not a Dst gate."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SRC=ROOT/"blind"
CODES=("gnn_dynamic_obs","gnn_identity","regular_dynamic_obs")


def require(test,why):
    if not test:
        raise ValueError(why)


def rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def paired():
    grid=np.arange("2023-01-01","2025-01-01",dtype="datetime64[h]")
    ix=np.arange(59,len(grid)-3)
    with np.load(SRC/"outputs/dst_evidence.npz",allow_pickle=False) as b, \
         np.load(SRC/"outputs/regular.npz",allow_pickle=False) as r:
        for arr in (b,r):
            np.testing.assert_array_equal(arr["indices"],ix)
        np.testing.assert_array_equal(b["t_start"],grid[ix])
        events=b["events0"]
        require(len(events)==50 and (np.diff(events)>24).all(),"separate events")
        models=list(b["models"])
        signals=b["signals"][0,:,-1]
        flags=[signals[models.index(k)] for k in CODES[:2]]+[r["signals"][0,-1]]
    def utc(t):
        return str(grid[t])+":00Z"
    ledger=rows(SRC/"tables/alert_ledger.csv")
    ref=rows(HERE/"common_alerts.csv")
    by_event=[]
    for k,signal in zip(CODES,flags):
        # No carry-over on suppressed edges, including a run that remains positive.
        last,prior=-3,False
        sent=set()
        for i,pos in zip(ix,signal.any(axis=1)):
            if pos and not prior and i-last>=3:
                sent.add(i)
                last=i
            prior=pos
        lead=[next((h for h in (3,2,1) if t-h in sent),0) for t in events]
        picked=[t-h for t,h in zip(events,lead) if h]
        require(len(picked)==len(set(picked)),"one-to-one")
        log=[r for r in ledger if r["model"]==k and r["seed"]=="ensemble" and float(r["threshold_nT"])==-50]
        require(sorted(utc(t) for t in sent)==sorted(a["t_start_utc"] for a in log if a["alert_id"]),"issues")
        require(sorted((utc(t),h) for t,h in zip(events,lead))==
                sorted((a["event_start_utc"],int(a["lead_to_end_h"] or 0)) for a in log if a["event_start_utc"]),
                "event ledger")
        regular=k==CODES[2]
        summary,=(a for a in ref if a["scenario"]==("regular" if regular else "blind")
                  and a["model"]==(CODES[0] if regular else k) and a["threshold"]=="-50")
        require([len(sent),len(picked),lead.count(1),lead.count(2),lead.count(3)]==
                [int(summary[z]) for z in ("alerts","hits","h1","h2","h3")],"shared rule")
        by_event.append(np.array(lead))
    table=[dict(event_start_utc=utc(t),event_end_utc=utc(t+1),blind_dynamic=u,blind_identity=v,regular_dynamic=w)
           for t,u,v,w in zip(events,*by_event)]
    results=[]
    for name,control in zip(("blind_identity","regular_dynamic"),by_event[1:]):
        for floor,metric in ((1,"hit"),(2,"early")):
            a,b=by_event[0]>=floor,control>=floor
            both,u,v,neither=[int(z.sum()) for z in (a&b,a&~b,b&~a,~a&~b)]
            n=u+v
            p=min(1.,2*sum(math.comb(n,i) for i in range(min(u,v)+1))/2**n)
            results.append(dict(threshold=-50,reference=name,metric=metric,n_events=len(a),both=both,
                           blind_dynamic_only=u,reference_only=v,neither=neither,discordant=n,p_exact=p))
    return {"blind_leads":table,"blind_pairs":results}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true",help="create two new audit tables, no overwrite")
    for_write=ap.parse_args().write
    for name,out in paired().items():
        path=HERE/(name+".csv")
        if for_write:
            with path.open("x",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=out[0],lineterminator="\n")
                w.writeheader()
                w.writerows(out)
        require(rows(path)==[{k:str(v) for k,v in r.items()} for r in out],name)
        print("PASS",name,len(out),"rows")
