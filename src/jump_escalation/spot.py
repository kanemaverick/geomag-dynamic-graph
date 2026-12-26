def spot(times, scores, basic, mode):
    """Return (sent, upgrades, canceled) for paired triggers in ascending time order.

    Boundaries:
    - ref keeps every trigger; low/joint cancel only basic triggers with score < 0.20
      (score None, score == 0.20, and non-basic triggers are kept).
    - First kept trigger emits. Normal emission requires t - last_sent >= 3 hours.
    - joint upgrade only within cooldown (0 <= t - last_sent < 3) and after a non-upgrade
      emission. Current trigger and last actual emission must both
      have non-None scores; current >= 0.50; current - last_emitted_score >= 0.25.
    - Upgrade emits, resets cooldown, and sets the no-consecutive-upgrade lock; a normal
      emission clears that lock.
    - Suppressed and canceled triggers
      update no state. Times must be strictly increasing.
    """
    if mode not in ("ref", "low", "joint"):
        raise ValueError("mode must be 'ref', 'low', or 'joint'")
    if not (len(times) == len(scores) == len(basic)):
        raise ValueError("times, scores and basic must have equal length")
    sent, upgrades, canceled = [], [], []
    last_t = last_score = None
    if any(t >= u for t, u in zip(times, times[1:])):
        raise ValueError('times must be strictly increasing')
    last_was_upgrade = False
    for t, s, b in zip(times, scores, basic):
        if mode != "ref" and b and s is not None and s < 0.20:
            canceled.append(t)
            continue
        if last_t is None or t - last_t >= 3:
            sent.append(t)
            last_t, last_score, last_was_upgrade = t, s, False
        elif (mode == "joint" and not last_was_upgrade
              and s is not None
              and last_score is not None and s >= 0.50
              and s - last_score >= 0.25):
            sent.append(t)
            upgrades.append(t)
            last_t, last_score, last_was_upgrade = t, s, True
    return sent, upgrades, canceled
