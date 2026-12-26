"""Independent alert audit (pure Python, no I/O)."""

def audit(events, issued):
    """Match alerts to crossing events one-to-one and report outcomes."""
    events = sorted(events)
    issued = sorted(issued)
    if len(set(events)) != len(events) or len(set(issued)) != len(issued):
        raise ValueError("duplicate timestamps")
    lead = {}
    false = []
    miss = []
    i = 0
    n = len(events)
    for t in issued:
        while i < n and events[i] < t:
            miss.append(events[i])
            i += 1
        if i < n and events[i] <= t + 2:
            e = events[i]
            lead[e] = e - t
            i += 1
        else:
            false.append(t)
    miss.extend(events[i:])
    early = [e for e in events if e in lead and lead[e] >= 1]
    return {"lead": lead, "false": false, "miss": miss, "early": early}
