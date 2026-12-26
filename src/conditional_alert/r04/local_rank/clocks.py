"""Audit raw triggers, dispatch times, chain matches and lost opportunities."""
import numpy as np
from .pairing import calendar, require


def timeline(t,eligible,events,raw,rule="cool3"):
    t,eligible,events,raw=map(np.asarray,(t,eligible,events,raw))
    calendar(t,eligible,events)
    require(raw.dtype==bool and raw.shape==t.shape and not (raw&~eligible).any(),"invalid raw vector")
    require(rule in ("cool3","merge24_same_raw"),"rule")
    keys={e-j:e for e in events.tolist() for j in (0,1,2)}
    when=t[raw].tolist()
    groups=[]
    blocked={}
    if rule=="cool3":
        last=-3
        for u in when:
            if u>=last+3:
                groups.append([u])
                last=u
            else:
                blocked[u]=last
    else:
        for u in when:
            if not groups or u-groups[-1][-1]>24:
                groups.append([u])
            else:
                groups[-1].append(u)
    pairs,alerts,chain,fa={},[],{},[]
    for group in groups:
        first=group[0]
        chain.update({u:first for u in group})
        matched=next((u for u in group if u in keys and keys[u] not in pairs),None)
        e=keys[matched] if matched is not None else None
        if e is None:
            fa.append(first)
        else:
            pairs[e]=matched
        alerts.append(dict(first=first,last=group[-1],n_raw=len(group),matched_t=matched,
                           event=e,lead=e-matched if e is not None else None, false=e is None))
    early={e for e,u in pairs.items() if e>u}
    counts=dict(raw=len(when),raw_bad=sum(u not in keys for u in when),issued=len(groups),
                early=len(early),two=sum(e-u==2 for e,u in pairs.items()),hits=len(pairs),
                missed=len(events)-len(pairs),false=len(fa))
    require(counts["issued"]==counts["hits"]+counts["false"],"alert accounting")
    return dict(rule=rule,counts=counts,raw=when,raw_bad=[u for u in when if u not in keys],
                chain=chain,alerts=alerts,blocked_by=blocked,matched=pairs,false_at=fa,early=early)


def event_trace(events,log):
    """Distinguish a blocked early raw trigger from losing the event's entire early chance."""
    raw=set(log["raw"])
    cool=log["rule"]=="cool3"
    sent=set(a["first"] for a in log["alerts"])
    blocker=log["blocked_by"]
    cases=[]
    for e in events.tolist():
        early_raw=[h for h in (e-2,e-1) if h in raw]
        too_raw=[h for h in (e-4,e-3) if h in raw]
        matched=log["matched"].get(e)
        lead=e-matched if matched is not None else -1
        row=dict(event=e,lead=lead,matched_t=matched,too_early_raw=too_raw,early_raw=early_raw,
                 same_raw=e in raw,past_raw=e+1 in raw,raw_hit=bool(early_raw or e in raw),
                 lost_early=bool(early_raw and lead<=0),lost_hit=bool((early_raw or e in raw) and lead<0))
        if cool:
            premature=[h for h in too_raw if h in sent]
            caught=[h for h in early_raw if h in blocker]
            by_early=[h for h in caught if blocker[h] in premature]
            row.update(too_early_fired=premature,blocked_early=caught,blocker=[blocker[h] for h in caught],
                       blocked_by_premature=by_early,affected=bool(by_early),
                       recovered=bool(by_early and lead>0),
                       lost_after_premature=bool(by_early and lead<=0),
                       only_same=bool(by_early and lead==0))
            require(row["lost_after_premature"]==row["lost_early"],"unexplained cooldown loss")
            require(not (e-1 in by_early and blocker[e-1]==e-4),"cooldown lasts too long")
        cases.append(row)
    require(sum(bool(r["early_raw"]) for r in cases)==log["counts"]["early"]+sum(r["lost_early"] for r in cases),
            "early event conservation")
    return cases
