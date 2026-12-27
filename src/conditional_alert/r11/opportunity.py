"""Retrospective checks. Never use a full-year ranking or future event for live decisions."""
from math import isfinite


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


def early_state(event, eligible, triggered, issued):
    """Classify a single first crossing on the cool3 issue clock."""
    possible = {event - 1, event - 2} & eligible
    if not possible:
        return "no_chance"
    fired = possible & triggered
    if not fired:
        return "no_trigger"
    if fired & issued:
        return "early"
    if not all({t-2, t-1} & issued for t in fired):
        raise ValueError("unexplained suppressed issue")
    return "blocked"


def within_event(event, score):
    """Return one of three outcomes, or None without a valid pair of times.

    score is a mapping restricted to eligible issue hours of this same year.
    """
    prefix = [score[t] for t in (event - 2, event - 1) if t in score]
    if not prefix or event not in score:
        return None
    if not all(isfinite(x) for x in prefix + [score[event]]):
        raise ValueError("nonfinite ranking")
    best = max(prefix)
    return "higher" if best > score[event] else "equal" if best == score[event] else "lower"
