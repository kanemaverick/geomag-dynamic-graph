"""Independent NumPy-only audit for the frozen 24h-merge warning protocol."""

import numpy as np


def evaluate(dst, idx, pred):
    """Return strict 1-to-1 warning counts for the -50 nT first-crossing rule."""
    dst = np.asarray(dst)
    idx = np.asarray(idx, dtype=np.int64)
    pred = np.asarray(pred)
    if idx.size == 0:
        return {
            "n_events": 0,
            "hits": 0,
            "early": 0,
            "misses": 0,
            "false_alarms": 0,
            "n_merged_alerts": 0,
        }

    thr = -50.0
    n = len(dst)
    t_lo = max(24, int(idx[0]) + 1)
    t_hi = min(n - 1, int(idx[-1]) + 3)

    events = []
    for te in range(t_lo, t_hi + 1):
        val = dst[te]
        if not np.isfinite(val) or val > thr:
            continue
        prev = dst[te - 24:te]
        if np.all(np.isfinite(prev)) and np.all(prev > thr):
            events.append(te)

    triggers = []
    for k, t in enumerate(idx):
        ti = int(t)
        if ti < 0 or ti >= n:
            continue
        if not np.isfinite(dst[ti]) or dst[ti] <= thr:
            continue
        if np.min(pred[k]) <= thr:
            triggers.append(ti)

    episodes = []
    for ta in triggers:
        if not episodes or ta - episodes[-1][-1] > 24:
            episodes.append([ta])
        else:
            episodes[-1].append(ta)

    used = set()
    leads = []
    for ep in episodes:
        for j, te in enumerate(events):
            if j in used:
                continue
            win = [ta for ta in ep if te - 3 <= ta <= te - 1]
            if win:
                used.add(j)
                leads.append(te - min(win))
                break

    hits = len(used)
    return {
        "n_events": int(len(events)),
        "hits": int(hits),
        "early": int(sum(lead >= 2 for lead in leads)),
        "misses": int(len(events) - hits),
        "false_alarms": int(len(episodes) - hits),
        "n_merged_alerts": int(len(episodes)),
    }
