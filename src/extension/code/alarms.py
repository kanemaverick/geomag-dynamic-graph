"""Forecast eligibility, 24-hour event history and archived one-to-one alert definitions."""
import numpy as np


def stamp(t, extra=0):
    return str(t.astype("datetime64[h]") + np.timedelta64(extra,"h")) + ":00Z"


def calendar(dst, prev, times, issues, threshold):
    # No extra forecasts from the preceding year. Its Dst resolves event labels only.
    v=np.r_[prev[-24:],dst]
    windows=np.lib.stride_tricks.sliding_window_view(v,25)
    crossed=np.isfinite(dst)&(dst<=threshold)
    quiet=np.isfinite(windows[:,:24])&(windows[:,:24]>threshold)
    truth=np.flatnonzero(crossed&quiet.all(1))
    current=np.isfinite(dst[issues])&(dst[issues]>threshold)
    ready=(np.isfinite(windows[issues,1:])&(windows[issues,1:]>threshold)).all(1)
    available=set(issues)
    rows=[]
    left=[]
    for j in np.flatnonzero(crossed[:24]):
        if np.all(np.isfinite(dst[:j])&(dst[:j]>threshold)):
            left.append(int(j))
    for j in sorted(set(truth)|set(left)):
        leads=[k for k in (1,2,3) if j-k in available]
        why=""
        if not leads:
            why="split_start" if j<=59 else ("split_end" if j>len(dst)-2 else "no_complete_forecast_row")
        rows.append(dict(threshold_nT=threshold,event_start_utc=stamp(times[j]),event_end_utc=stamp(times[j],1),
                    within_segment="left_censored" if j in left else "confirmed",
                    confirmed_using_prior_december=int(j in truth),available_leads="|".join(map(str,leads)),
                    n_available=len(leads),reason=why))
    return dict(threshold=threshold,times=times,issues=issues,current=current,ready=ready,events=truth,
                rows=rows,left=left,available=available)


def verify(pred,cal,mode,save_ledger=False):
    issues,thr,times=cal["issues"],cal["threshold"],cal["times"]
    risk=mode=="risk_3h"
    h=1 if mode=="pre_1h" else 3
    assert mode in ("pre_1h","pre_upto_3h","pre_3h_exact","risk_3h")
    valid=cal["ready"] if risk else cal["current"]
    alarm=(pred[:,2] if mode=="pre_3h_exact" else pred[:,:h].min(1))<=thr
    fired=issues[valid&alarm]
    if risk:
        episodes=[]
        for j in fired:
            if not episodes or j>=episodes[-1][0]+3:
                episodes.append([j])
    else:
        episodes=np.split(fired,np.flatnonzero(np.diff(fired)>24)+1) if len(fired) else []
    truth=cal["events"]
    hits={}
    ledger=[]
    for ep_id,ep in enumerate(episodes,1):
        pair=None
        for j in truth:
            if j in hits:
                continue
            s=next((i for i in ep if j-h<=i<j),None)
            if s is not None:
                pair=(j,s)
                hits[j]=j-s
                break
        if save_ledger:
            row=dict(outcome="hit" if pair else "false_alarm",alert_id=ep_id,first_issue_end_utc=stamp(times[ep[0]],1),
                last_issue_end_utc=stamp(times[ep[-1]],1),n_accepted_trigger_hours=len(ep))
            if pair:
                j,s=pair
                row.update(matched_issue_end_utc=stamp(times[s],1),event_end_utc=stamp(times[j],1),lead_h=j-s)
            ledger.append(row)
    E=len(truth)
    eligible={j for j in truth if any(j-k in cal["available"] for k in range(1,h+1))}
    complete={j for j in truth if all(j-k in cal["available"] for k in range(1,h+1))}
    A,H=len(episodes),len(hits)
    F=A-H
    assert set(hits)<=eligible and 0<=H<=A
    if save_ledger:
        for j in truth:
            if j not in hits:
                ledger.append(dict(outcome="miss" if j in eligible else "unforecastable",event_end_utc=stamp(times[j],1)))
    leads=list(hits.values())
    ratio=lambda a,b:a/b if b else np.nan
    row=dict(threshold_nT=thr,mode=mode,eligible_issue_hours=int(valid.sum()),raw_trigger_hours=len(fired),
             n_alerts=A,false_alarms=F,far=ratio(F,A),hits=H,n_events_all=E,
             n_events_confirmed_within_segment=int((truth>=24).sum()),n_left_censored=len(cal["left"]),
             n_eligible=len(eligible),n_complete=len(complete),n_unforecastable=E-len(eligible),
             misses_all=E-H,misses_eligible=len(eligible)-H,pod_all=ratio(H,E),pod_eligible=ratio(H,len(eligible)),
             csi_all=ratio(H,E+F),csi_eligible=ratio(H,len(eligible)+F),
             lead_1h=leads.count(1),lead_2h=leads.count(2),lead_3h=leads.count(3),
             mean_lead_h=float(np.mean(leads)) if H else np.nan,median_lead_h=float(np.median(leads)) if H else np.nan)
    return row,ledger
