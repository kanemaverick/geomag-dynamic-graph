# Alert rules and audit helpers. Pure functions, no I/O.

def _alerts(raw, rule):
    raw = list(raw)
    if not raw:
        return []
    if rule == "cool3":
        kept = [raw[0]]
        for r in raw[1:]:
            if r - kept[-1] >= 3:
                kept.append(r)
        return [(r, [r]) for r in kept]
    if rule == "merge24":
        chains = [[raw[0]]]
        for r in raw[1:]:
            if r - chains[-1][-1] <= 24:
                chains[-1].append(r)
            else:
                chains.append([r])
        return [(c[0], c) for c in chains]
    raise ValueError("unknown rule")

def audit(events, raw, rule):
    events = list(events)
    raw = list(raw)
    if raw != sorted(set(raw)) or events != sorted(set(events)):
        raise ValueError("Times must be strictly increasing")
    alerts = _alerts(raw, rule)
    used = [False] * len(alerts)
    hits = {}
    actual = {}
    for e in events:
        found = None
        for i, (_, rs) in enumerate(alerts):
            if used[i]:
                continue
            valid = [r for r in rs if 0 <= e - r <= 2]
            if valid:
                r = min(valid)
                found = (i, e - r)
                break
        if found is None:
            actual[e] = None
        else:
            used[found[0]] = True
            actual[e] = found[1]
            hits[e] = found[1]
    unmatched = {alerts[i][0] for i in range(len(alerts)) if not used[i]}
    outside = {r for r in raw if not any(0 <= e - r <= 2 for e in events)}
    blocked = set()
    for e in events:
        if any(1 <= e - r <= 2 for r in raw):
            if actual[e] is None or actual[e] < 1:
                blocked.add(e)
    return hits, unmatched, outside, blocked

def bucket(events, t):
    future = [e for e in events if e >= t]
    if not future:
        return "none"
    d = min(future) - t
    if d <= 2:
        return "near"
    if d <= 5:
        return "soon"
    if d <= 23:
        return "later"
    return "none"

def self_check():
    # cool3: gap 3 kept, gap 2 dropped
    assert [a for a, _ in _alerts([10, 12, 13, 16], "cool3")] == [10, 13, 16]
    # merge24: gap 24 joins, gap 25 splits
    assert [a for a, _ in _alerts([10, 34, 59, 60], "merge24")] == [10, 59]
    # Inputs are issue hours, not the preceding observation hours.
    assert audit([11], [8, 10, 11], "cool3") == ({11: 0}, {8}, {8}, {11})
    assert audit([11], [8, 10, 11], "merge24") == ({11: 1}, set(), {8}, set())
    assert audit([12, 37], [10, 12, 35], "merge24") == ({12: 2}, set(), set(), {37})
    assert audit([10], [10], "cool3") == ({10: 0}, set(), set(), set())
    # bucket boundaries
    assert [bucket([x], 100) for x in (100, 103, 106, 124, 99)] == [
        "near", "soon", "later", "none", "none"
    ]
    assert bucket([], 100) == "none"
    return True
