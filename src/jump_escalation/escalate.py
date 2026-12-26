def replay(times, scores, mode):
    """Replay base triggers with a 3h cooldown and optional escalation.

    times: ascending integer trigger hours.
    scores: (S, M, L, gate) for each trigger.
    Returns (kept, escalated): regular retained alarm times and escalation
    alarm times. Uses only current/past information; no side effects.
    """
    kept, escalated = [], []
    last_alarm = None          # most recent issued alarm (regular or upgrade)
    last_s = last_m = last_l = None
    last_gate = False
    can_escalate = False       # latest regular retained alarm not yet upgraded

    for t, (s, m, l, gate) in zip(times, scores):
        if last_alarm is not None and t <= last_alarm:
            continue
        if last_alarm is None or t - last_alarm >= 3:
            kept.append(t)
            last_alarm = t
            last_s, last_m, last_l = s, m, l
            last_gate = bool(gate)
            can_escalate = True
            continue

        # Inside cooldown: at most one upgrade of the latest regular alarm.
        if not can_escalate or mode == 'normal' or not gate:
            continue

        level = s >= 0.5
        rise = last_gate and (s - last_s >= 0.25)
        joint = level and rise
        if mode == 'level':
            ok = level
        elif mode == 'rise':
            ok = rise
        elif mode == 'joint':
            ok = joint
        elif mode == 'switch':
            ok = joint and (last_m + last_l > last_s) and (s >= m + l)
        else:
            ok = False

        if ok:
            escalated.append(t)
            last_alarm = t
            can_escalate = False

    return kept, escalated
