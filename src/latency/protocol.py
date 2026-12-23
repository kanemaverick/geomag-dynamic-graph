"""Pure NumPy specification shared by inference and independent scoring."""
import numpy as np

THRESHOLD=(-50.,-100.)
BLIND=False
SEEDS=(42,123,456)
GRID=np.arange(np.datetime64("2023-01-01T00"),np.datetime64("2025-01-01T00"))
YEARS=GRID.astype("datetime64[Y]").astype(int)+1970
PERIODS=("all",2023,2024)
MODELS=("persistence","ridge_index_sw","mlp_index_sw","nograph_station_gru",
        "gnn_identity","gnn_static_geo","gnn_dynamic_perm","gnn_dynamic_obs")
PAIRS=[("gnn_dynamic_obs",m) for m in MODELS[:-1]]+[("nograph_station_gru","mlp_index_sw")]
N_BOOT=5000
BOOT_SEED=20261223


def stamps(i,delta=0):
    return str(GRID[i]+np.timedelta64(delta,"h"))+":00Z"


def crossed(threshold,x):
    return np.isfinite(x)&(x<=threshold)


def ready_from_past(x,indices,threshold):
    if BLIND:
        return np.ones(len(indices),bool)
    past=x[indices[:,None]+np.arange(-24,0)]
    return (np.isfinite(past)&(past>threshold)).all(1)


def classify(threshold,x,previous,indices):
    full=np.r_[previous[-24:],x]
    hit=crossed(threshold,full)
    clear=np.isfinite(full)&~hit
    windows=np.lib.stride_tricks.sliding_window_view(clear,25)
    events=np.flatnonzero(hit[24:]&windows[:,:24].all(1))
    ready=ready_from_past(x,indices,threshold)
    assert indices.min()>=59 and indices.max()<=len(x)-4
    check=[k for k in range(len(x)) if hit[k+24] and clear[k:k+24].all()]
    np.testing.assert_array_equal(events,check)
    if not BLIND:
        np.testing.assert_array_equal(ready,[clear[k:k+24].all() for k in indices])
    left=[k for k in range(24) if hit[24+k] and clear[24:24+k].all()]
    return events,ready,np.array(left,dtype=int)


def split_mask(indices,period):
    if period=="all":
        return np.ones(len(indices),bool)
    return YEARS[indices]==period


def centered_moments(y,pred):
    e=pred-y
    yc=y-y.mean(0)
    # r(y+e,y) uses only centered sums. No per-hour measurement is exported.
    yy=(yc*yc).sum(0)
    ye=(yc*e).sum(0)
    direct=[np.corrcoef(y[:,k],pred[:,k])[0,1] if np.ptp(pred[:,k]) else np.nan for k in range(3)]
    ee=((e-e.mean(0))**2).sum(0)
    rmse=np.sqrt(np.mean(e**2,0))
    mae=np.abs(e).mean(0)
    return np.stack([yy,ye,ee,direct,rmse,mae])


def as_runs(cube):
    for i,m in enumerate(MODELS):
        for k,s in enumerate(SEEDS):
            yield i,k,m,str(s),cube[i,k]
        yield i,3,m,"ensemble",cube[i].mean(0)


def evaluate_alerts(threshold,indices,ready,trigger,events,model,seed):
    """Operational eligibility and one-to-one matches. Trigger contains forecast crossings only."""
    positive=trigger.any(axis=1)
    rises=positive & ~np.r_[False,positive[:-1]]
    keep=indices[ready&(rises if BLIND else positive)]
    opportunities=set(indices[ready])
    eligible={j for j in events if any(j-d in opportunities for d in range(1,4))}
    complete={j for j in events if all(j-d in opportunities for d in range(1,4))}
    issued=[]
    for t in keep:
        if not issued or t-issued[-1]>=3:
            issued.append(t)
    assert (np.diff(issued)>=3).all()
    hits={}
    ledger=[]
    base=dict(target='dst',threshold_nT=threshold,model=model,seed=seed)
    for number,t in enumerate(issued,1):
        k=np.searchsorted(events,t+1)
        matched=None
        for j in events[k:]:
            if j>t+3:
                break
            if j not in hits:
                matched=j
                hits[j]=t
                break
        forecast_h=np.flatnonzero(trigger[np.searchsorted(indices,t)])+1
        row=dict(**base,outcome="hit" if matched is not None else "false_alarm",alert_id=number,
                 t_start_utc=stamps(t),issue_end_utc=stamps(t,1),first_forecast_crossing_h=int(forecast_h[0]))
        if matched is not None:
            row.update(event_start_utc=stamps(matched),event_end_utc=stamps(matched,1),
                       lead_to_end_h=matched-t,lead_to_start_h=matched-t-1)
        row["same_hour_late"]=int(t in events and matched is None)
        ledger.append(row)
    for j in events:
        if j not in hits:
            ledger.append(dict(**base,outcome="miss" if j in eligible else "unforecastable",
                               event_start_utc=stamps(j),event_end_utc=stamps(j,1)))
    assert set(hits)<=eligible and len(hits)==len(set(hits.values()))
    leads=[j-t for j,t in hits.items()]
    assert all(1<=h<=3 for h in leads)
    a=len(issued)
    h=len(hits)
    f=a-h
    ratio=lambda x,y: x/y if y else "NA"
    via=[t for t in issued if any(t+k in hits for k in (1,2,3))]
    assert via==list(hits.values())
    return dict(**base,eligible_issue_hours=len(opportunities),trigger_hours=len(keep),suppressed=len(keep)-a,
               alerts=a,hits=h,false_alarms=f,far=ratio(f,a),events_all=len(events),
               events_internal=int((events>=24).sum()),events_eligible=len(eligible),
               events_complete=len(complete),events_unforecastable=len(events)-len(eligible),
               misses_all=len(events)-h,misses_eligible=len(eligible)-h,
               pod_all=ratio(h,len(events)),pod_eligible=ratio(h,len(eligible)),
               csi_all=ratio(h,len(events)+f),csi_eligible=ratio(h,len(eligible)+f),
               hits_lead_end_1=leads.count(1),hits_lead_end_2=leads.count(2),hits_lead_end_3=leads.count(3),
               mean_lead_end_h=np.mean(leads) if h else "NA",mean_lead_start_h=np.mean(leads)-1 if h else "NA",
               median_lead_end_h=np.median(leads) if h else "NA",median_lead_start_h=np.median(leads)-1 if h else "NA",
               late_false_alarms=sum(int(t in events) for t in issued),positive_lead_start=sum(int(l>1) for l in leads),
               prediction_positive_hours=int(positive.sum()),prediction_rises=int(rises.sum())),ledger


def events_table(threshold,indices,ready,events,left):
    available=set(indices[ready])
    for j in sorted(set(events)|set(left)):
        leads=[k for k in (1,2,3) if j-k in available]
        why=""
        if j not in events:
            why="not_first_with_december"
        elif not leads:
            why="split_start" if j<=59 else "no_eligible_issue"
        yield dict(target="dst",threshold_nT=threshold,event_start_utc=stamps(j),event_end_utc=stamps(j,1),
                   confirmed_with_december=int(j in events),confirmed_in_segment=int(j in events and j>=24),
                   left_censored_without_december=int(j in left),opportunities=len(leads),
                   possible_leads_to_end_h="|".join(map(str,leads)),reason=why)
