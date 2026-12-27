def blocked(events, triggers):
    """Report events missing a counted e-2/e-3 hit due to trigger cooldown."""
    retained = set()
    blocker = {}
    last = None
    for t in triggers:
        if last is None or t - last >= 3:
            retained.add(t)
            last = t
        else:
            blocker[t] = last

    result = {}
    for e in events:
        # A counted hit with at least 1h net lead is a retained trigger at e-2 or e-3.
        if (e - 2) in retained or (e - 3) in retained:
            continue
        # Only raw e-3/e-2 triggers provide a counted full-hour lead opportunity.
        candidates = [t for t in (e - 3, e - 2) if t in blocker]
        if candidates:
            earliest = min(candidates)
            result[e] = (earliest, blocker[earliest])
    return result
