import numpy as np


def timing(dst, issue, alarms, lo, hi, lag, cooldown):
    dst = np.asarray(dst, dtype=float)
    issue = np.asarray(issue, dtype=int).ravel()
    alarms = np.asarray(alarms, dtype=bool).ravel()

    events = []
    start = max(int(lo), 24)
    for e in range(start, int(hi)):
        if dst[e] <= -50.0:
            prev = dst[e - 24:e]
            if np.isfinite(prev).all() and (prev > -50.0).all():
                events.append(e)

    actual = issue + 1 + int(lag)
    mask = alarms & (actual >= lo) & (actual < hi)
    times = sorted(actual[mask].tolist())

    if cooldown:
        kept = []
        for t in times:
            if not kept or t - kept[-1] >= 3:
                kept.append(t)
        groups = [[t] for t in kept]
    else:
        groups = []
        for t in times:
            if not groups or t - groups[-1][-1] > 24:
                groups.append([t])
            else:
                groups[-1].append(t)

    used = [False] * len(events)
    hits = false_alarms = ge1 = ge2 = 0
    for grp in groups:
        chosen = -1
        chosen_t = None
        for i, e in enumerate(events):
            if used[i]:
                continue
            sel = None
            for t in grp:
                if e - 2 <= t <= e:
                    sel = t
                    break
            if sel is not None:
                chosen = i
                chosen_t = sel
                break
        if chosen < 0:
            false_alarms += 1
            continue
        used[chosen] = True
        hits += 1
        lead = events[chosen] - chosen_t
        if lead >= 1:
            ge1 += 1
        if lead >= 2:
            ge2 += 1

    return (len(events), hits, false_alarms, ge1, ge2)
