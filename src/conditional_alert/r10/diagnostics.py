"""Retrospective checks. Never use a full-year ranking or future event for live decisions."""
from bisect import bisect_left
from math import isfinite

BINS = ("previous", "next3_6", "next7_24", "none24", "short")


def offline_rank(t, eligible, scores, count=16):
    """Select separated hours with UTC tie breaks and report the entire cutoff tie."""
    if count <= 0 or len(t) != len(scores) or len(t) != len(eligible):
        raise ValueError("invalid ranking input")
    if any(b != a + 1 for a, b in zip(t, t[1:])):
        raise ValueError("one consecutive annual issue clock required")
    pool = sorted((-float(s), int(h)) for h, e, s in zip(t, eligible, scores)
                  if e and isfinite(s))
    chosen = []
    for neg, hour in pool:
        if all(abs(hour - j) >= 3 for _, j in chosen):
            chosen.append((neg, hour))
            if len(chosen) == count:
                return dict(hours=sorted(j for _, j in chosen),
                            cutoff=-neg,
                            tied=sum(q == neg for q, _ in pool),
                            selected_tied=sum(q == neg for q, _ in chosen))
    raise ValueError("too few separated eligible hours")


def false_bins(false_hours, events, n_hours):
    """Classify unmatched cool3 issues only, using the in-year event clock."""
    ev = tuple(int(e) for e in events)
    if any(b - a < 25 for a, b in zip(ev, ev[1:])) or any(e < 0 or e >= n_hours for e in ev):
        raise ValueError("invalid event calendar")
    out = {}
    for value in false_hours:
        t = int(value)
        if t in out or not 0 <= t <= n_hours - 3:
            raise ValueError("invalid false issue time")
        i = bisect_left(ev, t - 1)
        d = ev[i] - t if i < len(ev) else n_hours + 25
        if d == -1:
            label = "previous"
        elif d <= 2:
            raise ValueError("in-window hit cannot be a cool3 false alarm")
        elif d <= 6:
            label = "next3_6"
        elif d <= 24:
            label = "next7_24"
        elif t + 24 < n_hours:
            label = "none24"
        else:
            label = "short"
        out[t] = label
    return out


def partition(current, ref):
    """Counts for new, removed and common false alarms by the same issue hour."""
    shared = current.keys() & ref.keys()
    if any(current[t] != ref[t] for t in shared):
        raise ValueError("different calendars at shared hours")
    return {prefix + "_" + k: sum(mapping[t] == k for t in times)
            for prefix, mapping, times in (("new", current, current.keys() - shared),
                                           ("removed", ref, ref.keys() - shared),
                                           ("same", current, shared))
            for k in BINS}
