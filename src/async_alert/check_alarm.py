"""Pure geomagnetic alarm checks; no I/O."""

# Validate strict integer hour sequence.
def _ints(seq):
    out = list(seq)
    for i, x in enumerate(out):
        if type(x) is not int:
            raise ValueError("hours must be ints")
        if i and x <= out[i - 1]:
            raise ValueError("hours must be strictly increasing")
    return out

# Keep first, then keep only 3h after last kept.
def cool3(times, cool=3):
    out = []
    for t in times:
        if not out or t - out[-1] >= cool:
            out.append(t)
    return out

# Chain raw times when adjacent gaps are <= 24h.
def merge24(times, gap=24):
    chains = []
    for t in times:
        if not chains or t - chains[-1][-1] > gap:
            chains.append([t])
        else:
            chains[-1].append(t)
    return chains

# Match each event to the earliest alarm chain with a valid trigger.
def check(events, raw, rule):
    events = _ints(events)
    raw = _ints(raw)
    lo, hi = 0, 2
    if rule == 'cool3':
        chains = [[t] for t in cool3(raw)]
    elif rule == 'merge24':
        chains = merge24(raw)
    else:
        raise ValueError('Unknown rule')
    used, hit = set(), {}
    for e in events:
        for i, ch in enumerate(chains):
            if i in used:
                continue
            valid = [t for t in ch if lo <= e - t <= hi]
            if valid:
                used.add(i)
                hit[e] = e - valid[0]
                break
    unmatched = {chains[i][0] for i in range(len(chains)) if i not in used}
    outside = {t for t in raw if not any(lo <= e - t <= hi for e in events)}
    return hit, unmatched, outside

# Boundary and interaction checks.
def self_check():
    assert cool3([0, 2, 3, 5, 6]) == [0, 3, 6]
    assert merge24([0, 24, 48, 73]) == [[0, 24, 48], [73]]
    for rule in ('cool3', 'merge24'):
        assert check([10], [10], rule) == ({10: 0}, set(), set())
        assert check([10], [8], rule) == ({10: 2}, set(), set())
        assert check([10], [7], rule) == ({}, {7}, {7})
    assert check([4], [0, 2, 3], 'cool3') == ({4: 1}, {0}, {0})
    assert check([4], [0, 2, 3], 'merge24') == ({4: 2}, set(), {0})
    assert check([50], [0, 24, 49], 'merge24') == ({50: 1}, {0}, {0, 24})
    for bad in ([1, 1], [2, 1]):
        try:
            check([], bad, 'cool3')
        except ValueError:
            continue
        raise AssertionError('bad order')
    return True
