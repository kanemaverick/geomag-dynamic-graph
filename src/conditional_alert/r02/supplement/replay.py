"""Offline matching and lost-event attribution for merged raw triggers."""

import numpy as np

from .config import RULES, START
from .net import event_keys, need


def replay(f, events, gate, mask, rule="cool3"):
    """Match events after a three-hour cooldown or a 24-hour trigger chain.

    mask is the raw trigger series. gate only stratifies false alerts.
    Matching uses an actual trigger, while a false chain is dated at its start.
    """
    need(
        rule in RULES
        and mask.shape == gate.shape == f.valid.shape
        and mask.dtype.kind == gate.dtype.kind == "b"
        and not (mask & ~f.valid).any(),
        "raw clock",
    )
    ev = event_keys(f, events)
    raw = (np.flatnonzero(mask) + START).tolist()
    groups = []
    for t in raw:
        if rule == "cool3":
            if not groups or t >= groups[-1][0] + 3:
                groups.append([t])
        elif groups and t - groups[-1][-1] <= 24:
            groups[-1].append(t)
        else:
            groups.append([t])

    first, match, fa = {}, {}, set()
    for chain in groups:
        for t in chain:
            e = next((t + h for h in range(3) if t + h in ev and t + h not in match), None)
            if e is not None:
                first[e], match[e] = chain[0], t
                break
        else:
            fa.add(chain[0])
    issued = {q[0] for q in groups}
    bad = set(raw) - {e - h for e in ev for h in range(3)}
    early = {e for e, t in match.items() if e > t}
    g = sum(bool(gate[t - START]) for t in fa)
    stats = dict(
        n_events=len(ev),
        n_hours=len(f.valid),
        eligible=int(f.valid.sum()),
        raw=len(raw),
        raw_bad=len(bad),
        issued=len(issued),
        early=len(early),
        hits=len(match),
        false=len(fa),
        g_false=g,
        other_false=len(fa) - g,
        missed=len(ev) - len(match),
        two=sum(e - t == 2 for e, t in match.items()),
        blocked=len({e for e in ev - early if (e - 1 in raw or e - 2 in raw)}),
    )
    need(len(issued) == len(match) + len(fa), "duplicate match")
    return dict(
        raw=set(raw), issues=issued, bad=bad, first=first, hit=match, early=early, fa=fa, stats=stats
    )


def damage(j, trial):
    """Trace baseline hits suppressed by cooldown, including those recovered.

    Both arguments must come from the three-hour rule on the same calendar.
    """
    need(j["raw"] <= trial["raw"], "J must be preserved")
    losses = []
    for e, s in sorted(j["hit"].items()):
        if s in trial["issues"]:
            continue
        b = next((s - k for k in (1, 2) if s - k in trial["issues"]), None)
        need(b is not None, "cooldown attribution")
        losses.append(
            dict(
                e=e,
                j=s,
                prior=b,
                prior_add=b not in j["raw"],
                prior_false=b in trial["fa"],
                was_early=e in j["early"],
                lost_hit=e not in trial["hit"],
                lost_early=e in j["early"] - trial["early"],
            )
        )
    return losses
