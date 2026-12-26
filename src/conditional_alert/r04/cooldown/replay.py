"""Deterministic validation and replay. No sampled action histories."""

from math import inf

import numpy as np

from .core import START, event_set, require

RULES = ("cool3", "merge24_same_raw")


def raw_keys(clock, score, cutoff):
    require(score.shape == clock.valid.shape and np.isfinite(score).all(), "score clock")
    require(cutoff > 0 and not np.isnan(cutoff), "threshold")
    return tuple(map(int, clock.t[clock.valid & (score > 0) & (score >= cutoff)]))


def groups(raw, rule):
    require(rule in RULES, "rule")
    result = []
    prev = None
    for t in raw:
        require(prev is None or t > prev, "raw order")
        if rule == "cool3":
            if not result or t - result[-1][0] >= 3:
                result.append([t])
        elif not result or t - prev > 24:
            result.append([t])
        else:
            result[-1].append(t)
        prev = t
    return result


def replay(clock, events, raw, rule):
    """Match one event per issue or chain, retaining both first and matched times."""
    ev = event_set(clock, events)
    require(all(START <= t <= clock.n_hours - 3 and clock.valid[t - START] for t in raw),
            "invalid raw hour")
    matched, first, false = {}, {}, set()
    chains = groups(raw, rule)
    for chain in chains:
        for t in chain:
            e = next((t + h for h in range(3) if t + h in ev and t + h not in matched), None)
            if e is not None:
                matched[e] = t
                first[e] = chain[0]
                break
        else:
            false.add(chain[0])
    early = {e for e, t in matched.items() if e > t}
    bad = set(raw) - {e - h for e in ev for h in range(3)}
    issued = {chain[0] for chain in chains}
    require(len(issued) == len(matched) + len(false), "match accounting")
    stats = dict(n_events=len(ev), n_eligible=int(clock.valid.sum()), raw=len(raw),
                 raw_bad=len(bad), issued=len(issued), early=len(early),
                 two=sum(e - t == 2 for e, t in matched.items()), hits=len(matched),
                 missed=len(ev) - len(matched), false=len(false))
    return dict(raw=raw, bad=bad, issued=issued, chains=chains, early=early, matched=matched,
                first=first, false=false, stats=stats)


def select(clock, events, score):
    """Use only the validation calendar and all ties at each distinct candidate."""
    require(clock.split == "validation", "validation required")
    ev = event_set(clock, events)
    opportunity = any(t + h in ev for t in clock.t[clock.valid] for h in (1, 2))
    candidates = np.unique(score[clock.valid & (score > 0)])[::-1][:104]
    trials = []
    for c in [inf, *candidates]:
        raw = raw_keys(clock, score, c)
        s = replay(clock, events, raw, "cool3")["stats"]
        trials.append(dict(c=float(c), feasible=s["raw"] <= 104 and s["false"] <= 10, **s))
    best = max((x for x in trials if x["feasible"]),
               key=lambda v: (v["early"], v["hits"], -v["false"], -v["raw"], v["c"]))
    if not opportunity:
        reason = "no_early_opportunity"
    elif not len(candidates):
        reason = "no_positive_score"
    elif not any(x["feasible"] for x in trials[1:]):
        reason = "no_nonempty_feasible_cutoff"
    elif best["c"] == inf:
        reason = "silence_by_validation_order"
    else:
        reason = ""
    if reason:
        best = trials[0]
    return best, trials, reason


def paired(trial, reference):
    """Differences use event identity for hits and actual first issue for false alerts."""
    a, b = trial, reference
    return dict(gained=len(a["early"] - b["early"]), lost=len(b["early"] - a["early"]),
                gained_hits=len(a["matched"].keys() - b["matched"].keys()),
                lost_hits=len(b["matched"].keys() - a["matched"].keys()),
                new_false=len(a["false"] - b["false"]), gone_false=len(b["false"] - a["false"]),
                **{"d_" + k: a["stats"][k] - b["stats"][k]
                   for k in ("early", "hits", "false", "raw_bad", "issued")})
