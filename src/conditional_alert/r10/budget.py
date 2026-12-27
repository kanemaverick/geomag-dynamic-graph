"""Validation constraints on raw triggers, cooled issues and false alarms.

The reference is always calibrated under the original validation rule. All
decisions are immutable. Evaluation receives only a cutoff, never a quota.
"""
from dataclasses import dataclass
from math import inf, isfinite
from operator import index

POLICIES = ("F", "V", "R", "I", "B")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _values(scores, eligible):
    s, m = tuple(map(float, scores)), tuple(eligible)
    _check(len(s) == len(m) > 0 and all(map(isfinite, s)), "invalid full-hour ranking")
    _check(all(v in (True, False) for v in m), "nonbinary eligibility")
    return s, tuple(map(bool, m))


def _cool(raw):
    issued = []
    for t in raw:
        if not issued or t - issued[-1] >= 3:
            issued.append(t)
    return tuple(issued)


@dataclass(frozen=True)
class Trial:
    cutoff: float
    raw: int
    issued: int
    early: int
    hits: int
    false: int

    @property
    def feasible(self):
        return self.raw <= 104 and self.false <= 10

    @property
    def order(self):
        return self.early, self.hits, -self.false, -self.raw, self.cutoff


@dataclass(frozen=True)
class Budget:
    raw: int | None
    issued: int | None
    false: int | None = None

    def __post_init__(self):
        _check(self.raw is not None or self.issued is not None, "no volume constraint")
        if self.raw is not None:
            _check(0 <= index(self.raw) <= 104, "invalid raw count")
        if self.issued is not None:
            _check(0 <= index(self.issued) <= 104, "invalid issued count")
        if self.raw is not None and self.issued is not None:
            _check(self.issued <= self.raw and (self.issued == 0) == (self.raw == 0),
                   "invalid reference counts")
        if self.false is not None:
            _check(self.raw is not None and self.issued is not None and
                   0 <= index(self.false) <= min(10,self.issued), "invalid reference false count")

    def accepts(self, trial):
        return (trial.feasible and (self.raw is None or trial.raw <= self.raw)
                and (self.issued is None or trial.issued <= self.issued)
                and (self.false is None or trial.false <= self.false))


@dataclass(frozen=True)
class Decision:
    trial: Trial
    reason: str
    budget: Budget | None

    def apply(self, scores, eligible):
        """Uncapped, in calendar order. No validation counts enter the trigger."""
        s, m = _values(scores, eligible)
        c = self.trial.cutoff
        raw = tuple(t for t, (v, ok) in enumerate(zip(s, m), 61) if ok and v > 0. and v >= c)
        return raw, _cool(raw)


@dataclass(frozen=True)
class Validation:
    opportunity: bool
    trials: tuple

    def select(self, budget=None):
        def allowed(t):
            return t.feasible if budget is None else budget.accepts(t)
        valid = tuple(t for t in self.trials if allowed(t))
        best = max(valid, key=lambda t:t.order)
        reason = ("no_early_opportunity" if not self.opportunity else
                  "no_positive_score" if len(self.trials) == 1 else
                  "no_nonempty_feasible_cutoff" if len(valid) == 1 else
                  "silence_by_validation_order" if best.cutoff == inf else "")
        return Decision(self.trials[0] if reason else best, reason, budget)


def validation(scores, eligible, events):
    """Build the common validation table once, on uninterrupted hours starting at 61."""
    s, m = _values(scores, eligible)
    e = tuple(map(index, events))
    _check(all(24 <= k < len(s)+63 for k in e) and
           all(b-a >= 25 for a,b in zip(e,e[1:])), "annual onset keys")
    matched = {k-h:k for k in e for h in (0,1,2)}
    groups = {}
    opportunity = False
    for t,(v,ok) in enumerate(zip(s,m),61):
        if ok:
            opportunity |= matched.get(t,t) > t
            if v > 0.:
                groups.setdefault(v,[]).append(t)
    raw = []
    trials = [Trial(inf,0,0,0,0,0)]
    for cutoff in sorted(groups, reverse=True)[:104]:
        raw.extend(groups[cutoff])
        issued = _cool(sorted(raw))
        # Two issued hours differ by at least three, so their hit windows are disjoint.
        hits = sum(t in matched for t in issued)
        early = sum(matched.get(t,t) > t for t in issued)
        trials.append(Trial(cutoff,len(raw),len(issued),early,hits,len(issued)-hits))
    return Validation(opportunity,tuple(trials))


def reference_budget(reference, policy="V"):
    """Read the unmodified reference once. An absent ceiling leaves the original rule intact."""
    _check(policy in POLICIES, "unknown policy")
    a = reference.select().trial
    if policy == "F":
        return None
    if policy == "R":
        return Budget(a.raw, None)
    if policy == "I":
        return Budget(None, a.issued)
    return Budget(a.raw, a.issued, a.false if policy == "B" else None)


def policies(reference_scores, candidate_scores, eligible, events):
    """Five validation policies, one ranking table and no evaluation outcomes."""
    m, e = tuple(eligible), tuple(events)
    anchor = validation(reference_scores,m,e)
    shared = validation(candidate_scores,m,e)
    return anchor, shared, {k:shared.select(reference_budget(anchor,k)) for k in POLICIES}


def paired_validation(reference_scores, candidate_scores, eligible, events):
    """Convenience interface to the ordinary and dual-volume policies only."""
    a, f, policy = policies(reference_scores,candidate_scores,eligible,events)
    return a, f, policy["F"], policy["V"]
