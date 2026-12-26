"""Table A: independent clocks, validation budgets and full-calendar scores (no model fits)."""
from __future__ import annotations

import numpy as np

BINS = np.array([0., .01, .05, .10, .20, .40, .60, .80, 1.])
MASS = ("R", "p0", "p1", "p2", "p3", "p4", "remaining")
TOL = 1e-10


def require(cond, message):
    if not cond:
        raise ValueError(message)


def validate_clock(t, eligible, events):
    require(t.ndim == 1 and len(t) and t.dtype.kind in "iu" and t[0] == 61
            and (np.diff(t.astype(np.int64)) == 1).all(), "incomplete issue clock")
    require(eligible.dtype == bool and eligible.shape == t.shape, "invalid eligibility")
    require(events.ndim == 1 and events.dtype.kind in "iu" and
            ((events >= 24) & (events <= t[-1]+2)).all()
            and (np.diff(events.astype(np.int64)) >= 25).all(), "invalid event calendar")


def event_key(t, events):
    """First event at or after issue. -1 denotes no event within [t,t+2]."""
    e = np.r_[events.astype(np.int64), np.iinfo(np.int32).max][np.searchsorted(events, t)]
    return np.where(e-t <= 2, e, -1)


def check_probability(score, t):
    require(score.shape == t.shape and np.isfinite(score).all() and (score >= -TOL).all()
            and (score <= 1.+TOL).all(), "invalid probability")


def check_two_stage(pred, t):
    for k in (*MASS, "E", "H"):
        check_probability(pred[k], t)
    for v, expected in ((sum(pred[k] for k in MASS), 1.),
                        (pred["E"], pred["p1"]+pred["p2"]),
                        (pred["H"], pred["E"]+pred["p0"])):
        require(np.max(np.abs(v-expected)) <= TOL, "probability inconsistency")


def replay(t, eligible, events, raw, *, rule="cool3"):
    validate_clock(t, eligible, events)
    require(raw.shape == t.shape and raw.dtype == bool and not (raw & ~eligible).any(),
            "raw trigger on invalid row")
    require(rule in ("cool3", "merge24_same_raw"), "unknown rule")
    when = t[raw].astype(np.int64)
    e = event_key(when, events)
    bad = int((e < 0).sum())
    groups = []
    if rule == "cool3":
        last = -3
        for i, h in enumerate(when):
            if h >= last+3:
                groups.append([i])
                last = h
    elif len(when):
        groups = np.split(np.arange(len(when)), np.flatnonzero(np.diff(when) > 24)+1)
    matches, false_at, issued = {}, [], []
    for group in groups:
        chosen = next((i for i in group if e[i] != -1 and e[i] not in matches), None)
        if chosen is None:
            issued.append(int(when[group[0]]))
            false_at.append(issued[-1])
        else:
            issued.append(int(when[chosen]))
            matches[int(e[chosen])] = issued[-1]
    early_ids = {k for k, v in matches.items() if k-v in (1, 2)}
    total = int(eligible.sum())
    counts = dict(raw=len(when), issued=len(issued), issue_rate=len(issued)/total if total else None,
                  early=len(early_ids), two=sum(k-v == 2 for k, v in matches.items()),
                  hits=len(matches), missed=len(events)-len(matches), false=len(false_at), raw_bad=bad)
    return dict(counts=counts, early_ids=early_ids, matches=matches, false_at=false_at,
                issued_at=issued, raw_at=when.tolist())


def apply_cutoff(t, eligible, events, score, c):
    check_probability(score, t)
    require(c > 0 and not np.isnan(c), "invalid cutoff")
    return replay(t, eligible, events, eligible & (score > 0.) & (score >= c))


def choose(t, eligible, events, score):
    """Only call with the validation year. +inf competes with all feasible cutoffs."""
    validate_clock(t, eligible, events)
    check_probability(score, t)
    opportunity = eligible & (event_key(t, events) > t)
    candidates = np.unique(score[eligible & (score > 0.)])[::-1][:104]
    trials = []
    for c in np.r_[np.inf, candidates]:
        raw = eligible & (score > 0.) & (score >= c)
        out = replay(t, eligible, events, raw)["counts"]
        trials.append(dict(c=float(c), budget_ok=out["raw"] <= 104 and out["false"] <= 10, **out))
    valid = [trial for trial in trials if trial["budget_ok"]]
    reason = ("no_opportunity" if not opportunity.any() else "no_positive_score" if not len(candidates)
              else "no_feasible_trigger" if len(valid) == 1 else "")
    def rank(r):
        return r["early"], r["hits"], -r["false"], -r["raw"], r["c"]
    best = trials[0] if reason else max(valid, key=rank)
    return dict(best=best, trials=trials, reason=reason or ("disabled_wins" if best is trials[0] else ""))


def ap(score, truth):
    """Average precision via recall increments at the END of each tie group."""
    require(score.shape == truth.shape and truth.dtype == bool and np.isfinite(score).all(), "AP rows")
    if not truth.any():
        return None
    order = np.argsort(-score, kind="stable")
    endpoints = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    tp = truth[order].cumsum()[endpoints]
    return float((np.diff(np.r_[0, tp]) * (tp/(endpoints+1))).sum()/tp[-1])


def reliability(score, truth):
    require(score.shape == truth.shape and truth.dtype == bool, "calibration rows")
    check_probability(score, truth)
    index = np.searchsorted(BINS[1:-1], np.clip(score, 0., 1.), side="right")
    rows = []
    for i, (a, b) in enumerate(zip(BINS[:-1], BINS[1:])):
        mask = index == i
        n = int(mask.sum())
        rows.append(dict(lo=float(a), hi=float(b), include_hi=i == len(BINS)-2,
                         n=n, n_pos=int(truth[mask].sum()),
                         mean_score=float(score[mask].mean()) if n else None,
                         frequency=float(truth[mask].mean()) if n else None))
    return rows


def metrics(t, eligible, events, pred, *, target="E", z=None):
    """All eligible hours. AP always ranks early events, also for binary H scores."""
    validate_clock(t, eligible, events)
    require(target in ("E", "H") and target in pred, "wrong target")
    require(any(k in pred for k in ("p3", "p4")) == ("p3" in pred and "p4" in pred), "missing mass")
    if "p3" in pred:
        check_two_stage(pred, t)
    key = event_key(t, events)
    truth = dict(E=key > t, H=key >= t)
    if z is not None:
        require(z.shape == t.shape and np.isfinite(z).all(), "Z calendar")
        truth["R"] = z <= -50.
    values = dict(ap=ap(pred[target][eligible], truth["E"][eligible]), brier_E=None, brier_H=None,
                  brier_R=None, crps_Z=None, coverage90=None)
    calibration = {}
    for kind in ("E", "H", "R"):
        if kind in pred and kind in truth:
            check_probability(pred[kind], t)
            p, y = pred[kind][eligible], truth[kind][eligible]
            values["brier_"+kind] = float(((p-y)**2).mean()) if len(p) else None
            calibration[kind] = reliability(p, y)
    if z is not None and "location" in pred:
        from .audit import z_metrics
        m = z_metrics(pred, z, eligible)
        values.update(crps_Z=m["crps_Z"], coverage90=m["coverage90"])
    return values, calibration


def denominators(t, eligible, events):
    validate_clock(t, eligible, events)
    k = event_key(t, events)
    pos = k[(k > t) & eligible]
    return dict(n_events=len(events), n_eligible=int(eligible.sum()), n_positive_hours=len(pos),
                n_positive_events=len(np.unique(pos)))


def bootstrap(deltas):
    """Paired annual differences of counts, reported on the summed scale."""
    d = np.asarray(deltas, dtype=np.float64)
    require(d.ndim == 1 and len(d) >= 2 and np.isfinite(d).all(), "incomplete paired series")
    rng = np.random.default_rng(42)
    dist = d[rng.integers(len(d), size=(5000, len(d)))].sum(axis=1)
    lo, hi = np.quantile(dist, [.025, .975])
    return dict(total=float(d.sum()), loo_min=float(d.sum()-d.max()), lo=float(lo), hi=float(hi))
