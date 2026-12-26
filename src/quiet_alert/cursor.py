"""Audit event matches with an ordered event cursor, keeping every trigger in a chain."""


def audit(events, triggers, rule):
    events = sorted(events)
    groups = []
    for t in sorted(triggers):
        if rule == 'cool3':
            if not groups or t >= groups[-1][0]+3:
                groups.append([t])
        elif rule == 'merge24':
            if not groups or t > groups[-1][-1]+24:
                groups.append([t])
            else:
                groups[-1].append(t)
        else:
            raise ValueError(rule)

    pointer = 0
    hits, false = {}, []
    for group in groups:
        for t in group:
            while pointer < len(events) and events[pointer] <= t:
                pointer += 1
            if pointer < len(events) and events[pointer] <= t+3:
                hits[events[pointer]] = t
                pointer += 1
                break
        else:
            false.append(group[0])
    return hits, false
