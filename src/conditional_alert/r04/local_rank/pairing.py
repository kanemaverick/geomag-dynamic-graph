"""Build pairing weights on complete, eligible training rows only."""
import numpy as np

CLASSES = (("too_early", (4,3)), ("same",(0,)), ("past",(-1,)))
POSITIVE = (2,1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def calendar(t, eligible, events):
    require(t.ndim==1 and t.dtype.kind in "iu" and len(t)>0 and t[0]==61 and
            np.all(np.diff(t.astype(np.int64))==1), "continuous annual clock required")
    require(eligible.shape==t.shape and eligible.dtype==bool, "eligibility shape")
    require(events.ndim==1 and events.dtype.kind in "iu" and (events>=24).all() and
            (events<=int(t[-1])+2).all() and (np.diff(events.astype(np.int64))>=25).all(),
            "duplicated, implausible or unordered event calendar")


def year_block(year, t, eligible, complete, events, event_t, lead, z):
    """z is the training label one hour before issue. It never enters prediction."""
    t,eligible,complete,events,event_t,lead,z=map(np.asarray,(t,eligible,complete,events,event_t,lead,z))
    calendar(t,eligible,events)
    t=t.astype(np.int64)
    events=events.astype(np.int64)
    n=int(t[-1])+3
    require(complete.dtype==bool and np.array_equal(complete,t+4<n), "incomplete follow-up mask")
    require(z.shape==t.shape and np.isfinite(z).all() and lead.shape==event_t.shape==t.shape
            and lead.dtype.kind=="i" and event_t.dtype.kind=="i", "training label shape")
    # Event spacing makes the match in [t-1,t+4] unique.
    nearest=np.r_[events,n+99][np.searchsorted(events,t-1)]
    found=nearest<=t+4
    require(np.array_equal(lead,np.where(found,nearest-t,99)) and
            np.array_equal(event_t,np.where(found,nearest,-1)), "lead or event identity mismatch")
    require(np.array_equal((z<=-50.)[eligible],(lead==-1)[eligible]), "already-crossed label mismatch")
    require((z[lead==0]>-50.).all() and (z[lead==-1]<=-50.).all(),"crossing labels inconsistent")
    rows=np.flatnonzero(eligible & complete)
    compact=np.full(len(t),-1,dtype=np.int64)
    compact[rows]=np.arange(len(rows))
    target=np.isin(lead[rows],POSITIVE)
    groups=[]
    for e in events.tolist():
        def candidates(leads):
            pairs=[]
            for lag in leads:
                hour=e-lag
                j=hour-61
                if not 0<=j<len(t) or compact[j]<0:
                    continue
                require(event_t[j]==e and lead[j]==lag and (target[compact[j]]==(lag in POSITIVE)),
                        "counterexample overlaps a positive or another event")
                pairs.append((hour,int(compact[j])))
            return tuple(sorted(set(pairs)))
        positives=candidates(POSITIVE)
        neg={name:candidates(delays) for name,delays in CLASSES}
        groups.append((e,positives,neg))
    require(sum(len(p) for _,p,_ in groups)==int(target.sum()),"positive assignment")
    return dict(year=int(year),rows=rows,y=target,groups=groups,t=t[rows],hours=n)


def training_plan(blocks, fit_from, fit_through):
    """Each usable event has unit mass before the across-event normalization."""
    require(len(blocks)>0 and [b["year"] for b in blocks]==list(range(fit_from,fit_through+1)),
            "training year order, duplicate or wrong cutoff")
    total=sum(bool(pos) and any(neg.values()) for b in blocks for _,pos,neg in b["groups"])
    event_rows,edges=[],[]
    seen=set()
    offset=0
    for b in blocks:
        y=b["year"]
        for e,pos,neg in b["groups"]:
            require((y,e) not in seen, "duplicate event")
            seen.add((y,e))
            cat=[k for k in neg if neg[k]]
            formed=bool(pos and cat)
            row=dict(year=y,event=e,positive=len(pos),**{k:len(v) for k,v in neg.items()},
                     available_classes=len(cat),paired=formed,pairs=len(pos)*sum(map(len,neg.values())))
            event_rows.append(row)
            if not formed:
                continue
            for name in cat:
                weight=1./(total*len(cat)*len(pos)*len(neg[name]))
                for u,i in pos:
                    for v,j in neg[name]:
                        require(b["y"][i] and not b["y"][j] and u!=v,"invalid pair")
                        edges.append(dict(year=y,event=e,category=name,positive_t=u,negative_t=v,
                                          pos=offset+i,neg=offset+j,weight=weight))
        offset+=len(b["y"])
    require(len({(q["year"],q["event"],q["positive_t"],q["negative_t"]) for q in edges})==len(edges),
            "duplicate pair")
    weights=np.array([p["weight"] for p in edges],dtype=float)
    require(not total or abs(weights.sum()-1.)<1.e-12,"pair mass")
    return dict(y=np.concatenate([b["y"] for b in blocks]),events=event_rows,pairs=edges,
                n_paired=total,pos=np.array([p["pos"] for p in edges],dtype=np.int64),
                neg=np.array([p["neg"] for p in edges],dtype=np.int64),weight=weights)
