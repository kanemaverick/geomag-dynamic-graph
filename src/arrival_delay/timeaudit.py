"""Pure-Python audit for delayed geomagnetic warnings.

events: ordered crossing hours e.
inputs: sorted raw trigger hours t.
Actual dispatch time is a = t + 1 + d.
"""


def audit(events, inputs, d, rule):
    """Return (lead, false, bad) under cool3 or merge24."""
    events = list(events)
    shifted = [t + 1 + d for t in inputs]
    if shifted != sorted(set(shifted)) or events != sorted(set(events)):
        raise ValueError("Require strictly increasing times")

    if rule == "cool3":
        kept = []
        for a in shifted:
            if not kept or a - kept[-1] >= 3:
                kept.append(a)
        alarms = [[a] for a in kept]
    elif rule == "merge24":
        alarms = []
        for a in shifted:
            if alarms and a - alarms[-1][-1] <= 24:
                alarms[-1].append(a)
            else:
                alarms.append([a])
    else:
        raise ValueError("rule must be 'cool3' or 'merge24'")

    used = [False] * len(alarms)
    lead = {}
    for e in events:
        for i, chain in enumerate(alarms):
            if used[i]:
                continue
            for a in chain:
                if 0 <= e - a <= 2:
                    lead[e] = e - a
                    used[i] = True
                    break
            if used[i]:
                break

    false = [chain[0] for i, chain in enumerate(alarms) if not used[i]]
    bad = [
        a for a in shifted
        if not any(a <= e <= a + 2 for e in events)
    ]
    return lead, false, bad
