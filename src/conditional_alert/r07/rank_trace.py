"""Retrospective rank checks on a single locked year. Never use as model inputs."""
from bisect import bisect_left, bisect_right
from math import isfinite


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def trace(scores, events, raw, issued):
    """Use eligible hourly scores and the already fixed raw and 3-hour issue sets.

    Keys are integer hours in one year. Events are the complete annual list.
    No alternative alerts are selected.
    """
    ordered = sorted(scores.values())
    require(all(isfinite(v) for v in ordered), "nonfinite scores")
    k = len(raw)
    require(set(raw).issubset(scores) and all(scores[i] > 0 for i in raw), "trigger domain")
    if k:
        boundary = min(scores[i] for i in raw)
        require(len(ordered)-bisect_left(ordered, boundary) == k, "trigger order or split tie")
    emitted, blocked = [], {}
    for t in sorted(raw):
        if emitted and t-emitted[-1] < 3:
            blocked[t] = emitted[-1]
        else:
            emitted.append(t)
    require(set(emitted) == set(issued), "unexpected issue time")
    rows = {}
    for e in events:
        require(e not in rows, "repeated event")
        times = tuple(t for t in (e-2, e-1) if t in scores)
        fires = tuple(t for t in times if t in raw)
        sent = tuple(t for t in fires if t in issued)
        s = r = end = margin = None
        if times:
            s = max(scores[t] for t in times)
            r = len(ordered) - bisect_right(ordered, s) + 1
            end = len(ordered) - bisect_left(ordered, s)
            margin = k-r
            require(1 <= r <= end <= len(ordered) and (r <= k) == bool(fires)
                    and (not fires or end <= k), "rank and raw do not agree")
        rows[e] = dict(opportunities=len(times), score=s, r=r, last=end, k=k, margin=margin,
                       raw=fires, issued=sent, blocks=tuple((t, blocked[t]) for t in fires if t in blocked))
    return rows


def compare(new, ref):
    """Separate the change in K from the shift in best rank, including ties."""
    require(new["opportunities"] == ref["opportunities"], "different eligibility")
    dk = new["k"]-ref["k"]
    dr = dm = None
    status = "none"
    if new["opportunities"]:
        dr = ref["r"]-new["r"]
        dm = new["margin"]-ref["margin"]
        require(dm == dk + dr, "margin")
        status = ("inside" if new["last"] <= ref["k"] else
                  "outside" if new["r"] > ref["k"] else "straddles")
    return dict(delta_k=dk, rank_gain=dr, delta_margin=dm, at_reference_k=status)
