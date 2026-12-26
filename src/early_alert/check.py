"""Independent audit helper for Dst alarm verification (numpy only)."""

import numpy as np


def check(dst, issue, alarms, lo, hi, cooldown=False):
    """Evaluate alarms in the half-open statistical interval [lo, hi).

    Returns (events, hits, false_alarms, hits_ge_1h, hits_ge_2h), all ints.
    Events and alarm triggers are restricted to [lo, hi).  An event's quiet
    24-hour lookback may extend before lo because the full dst timeline is
    supplied.  Alarms are matched to events using the net lead e - t - 1.
    """
    d = np.asarray(dst, dtype=float)
    n = int(d.size)
    lo_i = max(0, int(lo))
    hi_i = min(n, int(hi))

    if hi_i <= lo_i:
        return (0, 0, 0, 0, 0)

    # A quiet hour is finite and strictly greater than -50 nT.
    quiet = np.isfinite(d) & (d > -50.0)
    bad = (~quiet).astype(np.int64)
    prefix = np.empty(n + 1, dtype=np.int64)
    prefix[0] = 0
    prefix[1:] = np.cumsum(bad)

    # Event e needs e >= 24, dst[e] finite and <= -50, and all of
    # dst[e-24:e] finite and > -50.
    start_e = max(lo_i, 24)
    if start_e < hi_i:
        e_idx = np.arange(start_e, hi_i, dtype=np.int64)
        prior_ok = (prefix[e_idx] - prefix[e_idx - 24]) == 0
        is_event = (
            np.isfinite(d[e_idx])
            & (d[e_idx] <= -50.0)
            & prior_ok
        )
        events = e_idx[is_event].astype(np.int64).tolist()
    else:
        events = []

    # Normalize the one-to-one issue/alarm arrays.
    issue_arr = np.asarray(issue).reshape(-1)
    alarms_arr = np.asarray(alarms, dtype=bool).reshape(-1)
    if issue_arr.size != alarms_arr.size:
        raise ValueError('Mismatched trigger vector')
    m = issue_arr.size
    if m == 0:
        issue_arr = np.empty(0, dtype=np.int64)
        alarms_arr = np.empty(0, dtype=bool)
    else:
        issue_arr = issue_arr[:m].astype(np.int64)
        alarms_arr = alarms_arr[:m]

    # Only triggers inside the statistical interval are evaluated.
    trig_mask = (
        alarms_arr
        & (issue_arr >= lo_i)
        & (issue_arr < hi_i)
    )
    trig = np.sort(issue_arr[trig_mask])

    # Build alarm entities.
    alarms_list = []
    if cooldown:
        # Keep a trigger only if it is more than 2 hours after the last kept
        # trigger: triggers at t+1 and t+2 are suppressed.
        last_kept = None
        for t in trig.tolist():
            if last_kept is None or t - last_kept > 2:
                alarms_list.append((t,))
                last_kept = t
    else:
        # Chain-merge adjacent triggers whose gap is <= 24 hours.
        for t in trig.tolist():
            if not alarms_list or t - alarms_list[-1][-1] > 24:
                alarms_list.append([t])
            else:
                alarms_list[-1].append(t)

    if not events:
        return (0, 0, int(len(alarms_list)), 0, 0)

    # Events are at least 25 hours apart (24 quiet hours before each event),
    # so their trigger windows [e-3, e-1] cannot overlap.
    window_owner = {}
    for eid, e in enumerate(events):
        window_owner[e - 3] = eid
        window_owner[e - 2] = eid
        window_owner[e - 1] = eid

    matched_events = set()
    hits = 0
    hits_1h = 0
    hits_2h = 0

    # Alarms are already chronological.  Each matches at most one event: the
    # earliest compatible event not matched by an earlier alarm.  The first
    # trigger of this alarm found in that event's window is the earliest t in
    # [e-3, e-1].
    for alarm_triggers in alarms_list:
        for t in alarm_triggers:
            eid = window_owner.get(t)
            if eid is None or eid in matched_events:
                continue
            matched_events.add(eid)
            lead = events[eid] - t - 1
            hits += 1
            if lead >= 1:
                hits_1h += 1
            if lead >= 2:
                hits_2h += 1
            break

    false_alarms = len(alarms_list) - hits
    return (
        int(len(events)),
        int(hits),
        int(false_alarms),
        int(hits_1h),
        int(hits_2h),
    )
