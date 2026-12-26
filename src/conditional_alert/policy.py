"""Pure hour-indexed decisions, forward labels and one-to-one replay.

Arrays are dense on issue t=61..n-3. Indices in exported ledgers are UTC
hours from Jan 1, never offsets into a compressed list of eligible hours.
No filesystem operations, model fitting outside V, or late-year entry points.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from itertools import product
from math import inf, isfinite
import re
from typing import Iterable

import numpy as np


START = 61
DEV = tuple(range(2015, 2022))
GRID = tuple(product((1.0, 1.25, 1.5), (0.25, 0.50, 0.75)))
SHIFTS = {"base": (0., 0.), "mc-": (-.01, 0.), "mc+": (.01, 0.),
          "r-": (0., -.05), "r+": (0., .05)}
VARIANTS = ("main", "noV", "noU", "cancel_only", "add_only")
RULES = ("cool3", "merge24_same_raw", "merge24_legacy")
FEATURES = ("R", "p0", "p1", "p2", "p3", "p4", "U", "D", "dDst6", "Bz", "south")
TOL = 1e-10


class Invalid(ValueError):
    """Invalid dependency. Never eligible for a V=0 fallback."""


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def fingerprint(value, name):
    check(isinstance(value, str) and re.fullmatch("[a-fA-F0-9]{64}", value),
          "missing/invalid SHA256: " + name)
    return value.lower()


def flag(x, size, name):
    a = np.asarray(x)
    check(a.shape == (size,) and a.dtype.kind == "b", name + ": dense boolean required")
    return a


def freeze(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def stamp(year, t):
    if t is None:
        return None
    return (datetime(year, 1, 1, tzinfo=timezone.utc) +
            timedelta(hours=int(t))).strftime("%Y-%m-%dT%H:00:00Z")


@dataclass(frozen=True)
class Clock:
    year: int
    n: int
    eligible: np.ndarray
    synthetic: bool = False

    def __post_init__(self):
        check(type(self.year) is int and 2013 <= self.year <= 2021, "outside forward/dev years")
        check(type(self.n) is int and 65 <= self.n <= (365 + calendar.isleap(self.year))*24,
              "invalid year length")
        check(self.synthetic or self.n == (365 + calendar.isleap(self.year))*24,
              "truncated calendar")
        object.__setattr__(self, "eligible", freeze(flag(self.eligible, self.size, "eligible")))

    @property
    def size(self):
        return self.n - 63

    @property
    def hours(self):
        return np.arange(START, self.n-2)

    def verify_keys(self, year, issue_utc):
        check(np.array_equal(year, np.full(self.size, self.year)), "year keys")
        keys = np.asarray(issue_utc)
        check(keys.shape == (self.size,) and
              np.array_equal(keys, [stamp(self.year, t) for t in self.hours]),
              "issue_utc gap, duplicate or wrong clock")

    def raw(self, values):
        raw = flag(values, self.size, "raw")
        check(not (raw & ~self.eligible).any(), "ineligible raw trigger")
        return raw


def event_set(clock, events):
    seq = tuple(events)
    check(all(isinstance(e, (int, np.integer)) and 24 <= e < clock.n for e in seq),
          "event outside calendar")
    seq = tuple(map(int, seq))
    check(all(b-a >= 25 for a, b in zip(seq, seq[1:])), "bad first-crossing sequence")
    return frozenset(seq)


@dataclass(frozen=True)
class Source:
    """Canonical adapter fields. Per-file SHA256 checks belong to the reader."""
    year: int
    split: str
    fit_through: int
    input_hash: str
    fit_hash: str
    model_hash: str
    config_hash: str
    fit_from: int = 2012
    track: str = "FOLD"
    view: str = "11"
    status: str = "ok"
    quadrature: int = 32

    def verify(self, year, split, cutoff):
        check((self.year, self.split, self.fit_from, self.fit_through) ==
              (year, split, 2012, cutoff), "wrong forward or formal fit chronology")
        check((self.track, self.view, self.quadrature) == ("FOLD", "11", 32),
              "only ordinary FOLD 11, 32 points")
        check(self.status in ("ok", "sparse"), "upstream unavailable: " + str(self.status))
        for name in ("input_hash", "fit_hash", "model_hash", "config_hash"):
            fingerprint(getattr(self, name), name)


@dataclass(frozen=True)
class Forecast:
    """Only online inputs. mass=[R,p0..p4,remaining], visible=[D,dDst6,Bz,south]."""
    clock: Clock
    source: Source
    mass: np.ndarray
    visible: np.ndarray

    def __post_init__(self):
        k, s = self.clock, self.source
        check(s.split in ("forward", "validation", "evaluation"), "unsupported split")
        cutoff = k.year - (2 if s.split == "evaluation" else 1)
        s.verify(k.year, s.split, cutoff)
        check((s.split == "forward" and 2013 <= k.year <= 2019) or
              (s.split == "validation" and k.year+1 in DEV) or
              (s.split == "evaluation" and k.year in DEV), "outside permitted split")
        for name, width in (("mass", 7), ("visible", 4)):
            x = np.array(getattr(self, name), dtype=np.float64, copy=True)
            check(x.shape == (k.size, width), name + " dimensions")
            check(np.isfinite(x[k.eligible]).all(), name + " nonfinite eligible input")
            # Ineligible placeholders never participate in decisions or scaling.
            x[~k.eligible] = 0.
            if name == "mass":
                a = x[k.eligible]
                check((a >= -TOL).all() and (a <= 1+TOL).all() and
                      (np.abs(a.sum(axis=1)-1.) <= TOL).all(), "probability mass invalid")
                x[~k.eligible, -1] = 1.
            object.__setattr__(self, name, freeze(x))

    @property
    def R(self):
        return self.mass[:, 0]

    @property
    def E(self):
        return self.mass[:, 2]+self.mass[:, 3]

    @property
    def U(self):
        h = self.mass[:, 1]+self.E
        return self.E + .25*h - .50*(1.-h)

    def features(self):
        return np.column_stack((self.mass[:, :6], self.U, self.visible))


def formal_pair(fold, val, test):
    check(fold in DEV, "non-development fold")
    val.source.verify(fold-1, "validation", fold-2)
    test.source.verify(fold, "evaluation", fold-2)
    check(val.clock.synthetic == test.clock.synthetic, "mixed evidence")
    for key in ("fit_hash", "model_hash", "config_hash"):
        check(getattr(val.source, key) == getattr(test.source, key),
              "changed formal component: " + key)


@dataclass(frozen=True)
class Branch:
    """Excluded rows have NaN reward. -1 denotes no s or no matched e."""
    source: Source
    synthetic: bool
    n: int
    eligible: np.ndarray
    pre_free: np.ndarray
    fired: np.ndarray
    included: np.ndarray
    reason: np.ndarray
    s: np.ndarray
    e: np.ndarray
    reward: np.ndarray
    x: np.ndarray


def forward_labels(f: Forecast, events: Iterable[int], *, available=None):
    """Build labels only. The reported reference trajectory never reads a label."""
    k = f.clock
    f.source.verify(k.year, "forward", k.year-1)
    ev = event_set(k, events)
    present = (np.ones(k.n, dtype=bool) if available is None else
               flag(available, k.n, "calendar presence"))
    free = np.empty(k.size, dtype=bool)
    fired = np.zeros_like(free)
    wants = k.eligible & (f.U > 0) & present[k.hours]
    last = -3
    for i, t in enumerate(k.hours):
        free[i] = t-last >= 3
        if free[i] and wants[i]:
            fired[i] = True
            last = t

    reason = np.full(k.size, "included", dtype="U16")
    s = np.full(k.size, -1, dtype=int)
    e = s.copy()
    reward = np.full(k.size, np.nan)
    for i, t in enumerate(k.hours):
        if t+4 >= k.n:
            reason[i] = "year_end"
        elif not present[t:t+5].all():
            reason[i] = "gap"
        elif not k.eligible[i]:
            reason[i] = "ineligible"
        elif not free[i]:
            reason[i] = "cooldown"
        else:
            reward[i] = 0.
            for j in (i+1, i+2):
                if not wants[j]:
                    continue
                issue = s[i] = j+START
                hit = next((issue+h for h in (0, 1, 2) if issue+h in ev), -1)
                e[i] = hit
                reward[i] = -.50 if hit < 0 else (.25 if hit == issue else 1.25)
                break
    # Keep gap counts for audit. No blocks with a broken calendar can enter V.
    keep = reason == "included"
    if not present.all() and not (reason == "gap").any():
        raise Invalid("calendar gap outside label rows")
    return Branch(f.source, k.synthetic, k.n, k.eligible, *map(freeze, (
        free, fired, keep, reason, s, e, reward, f.features()[keep])))


def support(blocks):
    blocks = tuple(blocks)
    check(len(blocks) > 0, "missing forward folds")
    counts = dict(total=0, decision=0, year_end=0, gap=0, ineligible=0, cooldown=0,
                  s1=0, s2=0, no_trigger=0, nonzero=0, positive=0, negative=0,
                  zero_lead=0, early=0)
    distinct = {key: set() for key in ("issues", "false_issues", "hit_events",
                                        "zero_lead_events", "early_events")}
    values = set()
    for b in blocks:
        y = b.source.year
        counts["total"] += len(b.reason)
        for key in ("year_end", "gap", "ineligible", "cooldown"):
            counts[key] += int(np.sum(b.reason == key))
        keep = b.included
        check(b.x.shape == (int(keep.sum()), 11) and np.isfinite(b.x).all() and
              np.isfinite(b.reward[keep]).all() and np.isnan(b.reward[~keep]).all(),
              "invalid forward training rows")
        t = np.flatnonzero(keep)+START
        s, e, r = b.s[keep], b.e[keep], b.reward[keep]
        counts["decision"] += len(t)
        for key, mask in (("s1", s == t+1), ("s2", s == t+2), ("no_trigger", s < 0),
                          ("nonzero", r != 0), ("positive", r > 0), ("negative", r < 0),
                          ("zero_lead", r == .25), ("early", r == 1.25)):
            counts[key] += int(mask.sum())
        for key, a in (("issues", s[s >= 0]), ("false_issues", s[r < 0]),
                       ("hit_events", e[r > 0]), ("zero_lead_events", e[r == .25]),
                       ("early_events", e[r == 1.25])):
            distinct[key].update((y, int(v)) for v in a)
        values.update(r.tolist())
    check(counts["total"] == sum(counts[x] for x in
          ("decision", "year_end", "gap", "ineligible", "cooldown")), "exclusion counts")
    check(counts["decision"] == counts["s1"]+counts["s2"]+counts["no_trigger"] and
          counts["nonzero"] == counts["positive"]+counts["negative"], "branch counts")
    counts.update({key: len(v) for key, v in distinct.items()})
    counts["reward_values"] = len(values)
    for key in ("decision", "year_end", "gap", "ineligible", "cooldown",
                "s1", "s2", "no_trigger", "nonzero", "positive", "negative",
                "zero_lead", "early"):
        denominator = counts["total" if key in
                             ("decision", "year_end", "gap", "ineligible", "cooldown")
                             else "decision"]
        counts[key+"_rate"] = counts[key]/denominator if denominator else None
    return counts


def lack_of_support(stats):
    return tuple(name for name, condition in (
        ("no_rows", stats["decision"] == 0),
        ("all_zero", stats["decision"] > 0 and not stats["nonzero"]),
        ("one_value", stats["reward_values"] == 1),
        ("nonzero_lt10", stats["nonzero"] < 10),
        ("hit_events_lt3", stats["hit_events"] < 3),
        ("false_issues_lt3", stats["false_issues"] < 3)) if condition)


@dataclass(frozen=True)
class WaitModel:
    fold: int
    synthetic: bool
    status: str
    reasons: tuple
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    training_hash: str
    stats: dict

    def payload(self):
        return dict(fold=self.fold, synthetic=self.synthetic, status=self.status,
                    reasons=list(self.reasons), features=list(FEATURES), ridge=10,
                    mean=self.mean.tolist(), scale=self.scale.tolist(),
                    coef=self.coef.tolist(), intercept=self.intercept,
                    training_hash=self.training_hash, stats=self.stats)

    def predict(self, f: Forecast):
        check(f.clock.synthetic == self.synthetic, "mixed evidence")
        check(f.source.split in ("validation", "evaluation"), "no V on forward inputs")
        f.source.verify(self.fold-(f.source.split == "validation"),
                        f.source.split, self.fold-2)
        check(self.status in ("ok", "no_wait_support"), "invalid V")
        if self.status == "no_wait_support":
            return np.zeros(f.clock.size)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = (f.features()-self.mean)/np.where(self.scale > 0, self.scale, 1.)
            z[:, self.scale == 0] = 0.
            # Same row arithmetic for a prefix alone or as part of the full year.
            v = self.intercept + np.sum(z*self.coef, axis=1)
        check(np.isfinite(v).all(), "nonfinite V")
        return np.where(f.clock.eligible, np.clip(v, -.5, 1.25), 0.)


def fit_wait(fold: int, blocks: Iterable[Branch]):
    blocks = tuple(blocks)
    check(fold in DEV and tuple(b.source.year for b in blocks) == tuple(range(2013, fold-1)),
          "missing, non-forward, duplicate or reordered b")
    for b in blocks:
        b.source.verify(b.source.year, "forward", b.source.year-1)
        check(b.synthetic == blocks[0].synthetic, "mixed evidence")
    stats = support(blocks)
    check(stats["gap"] == 0, "calendar gap invalidates V")
    training_hash = digest([dict(source=vars(b.source),
                                 rows=sha256(b.x.astype("<f8").tobytes() +
                                      b.reward[b.included].astype("<f8").tobytes() +
                                      b.included.tobytes()).hexdigest()) for b in blocks])
    reasons = lack_of_support(stats)
    blank = freeze(np.zeros(len(FEATURES)))
    if reasons:
        return WaitModel(fold, blocks[0].synthetic, "no_wait_support", reasons,
                         blank, blank, blank, 0., training_hash, stats)
    x = np.concatenate([b.x for b in blocks])
    y = np.concatenate([b.reward[b.included] for b in blocks])
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            mu, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
            sd[sd < 1e-8] = 0.
            z = (x-mu)/np.where(sd > 0, sd, 1.)
            z[:, sd == 0] = 0.
            design = np.column_stack((np.ones(len(z)), z))
            penalty = np.diag([0.] + [10.]*len(FEATURES))
            beta = np.linalg.solve(design.T@design + penalty, design.T@y)
            check(np.isfinite(np.r_[mu, sd, beta]).all(), "nonfinite wait parameters")
    except (np.linalg.LinAlgError, FloatingPointError) as err:
        raise Invalid("wait fit numeric failure") from err
    return WaitModel(fold, blocks[0].synthetic, "ok", (), freeze(mu), freeze(sd),
                     freeze(beta[1:]), float(beta[0]), training_hash, stats)


@dataclass(frozen=True)
class Action:
    raw: np.ndarray
    kept: np.ndarray
    added: np.ndarray
    removed: np.ndarray


def actions(f: Forecast, j_raw, v, c, m, r, variant="main", perturb="base"):
    """Pre-cooldown decisions only. No event, gate, future eligibility or past issue."""
    check(f.source.split in ("validation", "evaluation"), "formal hours only")
    check((m, r) in GRID and variant in VARIANTS and perturb in SHIFTS, "unapproved rule")
    check(variant == "main" or perturb == "base", "no perturbed diagnostic arms")
    check(c > 0 and (isfinite(c) or c == inf), "invalid c")
    v = np.asarray(v, dtype=float)
    check(v.shape == (f.clock.size,) and np.isfinite(v).all() and
          (v >= -.5).all() and (v <= 1.25).all(), "invalid V prediction")
    j = f.clock.raw(j_raw)
    dc, dr = SHIFTS[perturb]
    threshold = inf if c == inf else m*c+dc
    low = f.R < r+dr
    kept = j.copy() if variant == "add_only" else j & low
    added = f.clock.eligible & ~j & low & (f.E > 0) & (f.E >= threshold)
    if variant == "cancel_only":
        added[:] = False
    elif variant != "noU":
        added &= f.U > (0. if variant == "noV" else np.maximum(0., v))
    return Action(kept | added, kept, added, j & ~kept)


def groups(raw, rule):
    check(rule in RULES, "unsupported merge/cooling rule")
    batches = []
    for t in raw:
        if rule == "cool3":
            if not batches or t-batches[-1][0] >= 3:
                batches.append([t])
        elif not batches or t-batches[-1][-1] > 24:
            batches.append([t])
        else:
            batches[-1].append(t)
    return batches


@dataclass(frozen=True)
class Replay:
    rule: str
    events: frozenset
    raw: frozenset
    issued: frozenset
    hit: dict          # event -> actual trigger that matches
    first: dict        # event -> first issue of its chain
    false: frozenset
    bad: frozenset
    blocked: frozenset
    counts: dict

    @property
    def early(self):
        return frozenset(e for e, t in self.hit.items() if e > t)


def replay(clock: Clock, events, gate, raw, rule="cool3"):
    ev = event_set(clock, events)
    gate = flag(gate, clock.size, "gate")
    times = (np.flatnonzero(clock.raw(raw))+START).tolist()
    batches = groups(times, rule)
    hit, first, false = {}, {}, set()
    for chain in batches:
        for t in chain:
            match = next((t+h for h in (0, 1, 2) if t+h in ev and t+h not in hit), None)
            if match is not None:
                hit[match], first[match] = t, chain[0]
                break
        else:
            false.add(chain[0])
    raw = frozenset(times)
    issued = frozenset(chain[0] for chain in batches)
    bad = raw.difference(e-h for e in ev for h in (0, 1, 2))
    early = {e for e, t in hit.items() if e > t}
    blocked = frozenset(e for e in ev-early if e-1 in raw or e-2 in raw)
    g_false = sum(bool(gate[t-START]) for t in false)
    eligible = int(clock.eligible.sum())
    counts = dict(n_events=len(ev), n_hours=clock.size, n_eligible=eligible,
                  raw=len(raw), raw_bad=len(bad), issued=len(issued),
                  issue_rate=len(issued)/eligible if eligible else None,
                  early=len(early), two=sum(e-t == 2 for e, t in hit.items()),
                  hits=len(hit), missed=len(ev)-len(hit), false=len(false),
                  g_false=g_false, other_false=len(false)-g_false,
                  stale=len(bad.intersection(e+1 for e in ev)),
                  soon=len(bad.intersection(e-h for e in ev for h in (3, 4, 5))),
                  blocked=len(blocked))
    check(len(issued) == len(hit)+len(false), "inconsistent matching")
    return Replay(rule, ev, raw, issued, hit, first, frozenset(false), bad, blocked, counts)


@dataclass(frozen=True)
class Operation:
    c: float
    status: str
    report: Replay
    trials: tuple


def validation_point(f: Forecast, events, gate):
    """Select c on independent E only. Enforce all ties, including the 104th."""
    k = f.clock
    f.source.verify(k.year, "validation", k.year-1)
    events = tuple(events)
    ev = event_set(k, events)
    e = f.E
    values = np.unique(e[k.eligible & (e > 0)])[::-1][:104]
    opportunity = any(t+1 in ev or t+2 in ev for t in k.hours[k.eligible])
    zero = replay(k, events, gate, np.zeros(k.size, dtype=bool))
    trials = [dict(c=inf, raw=0, issued=0, early=0, hits=0, false=0, feasible=True)]
    best = (0, 0, 0, 0, inf)
    report = zero
    feasible = 0
    for value in values:
        s = replay(k, events, gate, k.eligible & (e > 0) & (e >= value))
        q = s.counts
        ok = q["raw"] <= 104 and q["false"] <= 10
        trials.append(dict(c=float(value), feasible=ok,
                           **{key: q[key] for key in ("raw", "issued", "early", "hits", "false")}))
        if not ok:
            continue
        feasible += 1
        key = (q["early"], q["hits"], -q["false"], -q["raw"], float(value))
        if opportunity and key > best:
            best, report = key, s
    status = ("no_opportunity" if not opportunity else "no_positive" if not len(values)
              else "no_feasible" if not feasible else "off_wins" if best[-1] == inf else "ok")
    return Operation(best[-1], status, report, tuple(trials))


def j_effects(j: Replay, combo: Replay, a: Action):
    """Separate filtering, retained J hits blocked by an earlier warning, and net loss."""
    check(j.events == combo.events and j.rule == combo.rule, "different calendars")
    check(combo.raw == frozenset((np.flatnonzero(a.raw)+START).tolist()), "action mismatch")
    removed = frozenset((np.flatnonzero(a.removed)+START).tolist())
    check(removed == j.raw-combo.raw, "J removals mismatch")
    added = combo.raw-j.raw
    notes = []
    for s in sorted(removed):
        e = next((e for e, t in j.hit.items() if t == s), None)
        notes.append(dict(cause="R_filter", s=s, e=e, blocker=None, source=None,
                          is_add=None, blocker_false=None, j_issued=s in j.issued,
                          lost_hit=e not in combo.hit if e is not None else None,
                          lost_early=e in j.early-combo.early if e is not None else None))
    counts = dict(gained_vs_j=len(combo.early-j.early), lost_vs_j=len(j.early-combo.early))
    keys = ("j_blocked_hits", "j_blocked_early", "j_lost_hits", "j_lost_early")
    if j.rule != "cool3":
        counts.update(dict.fromkeys(keys))
        return counts, notes
    for e, s in sorted(j.hit.items()):
        if s not in combo.raw or s in combo.issued:
            continue
        prev = next((s-i for i in (1, 2) if s-i in combo.issued), None)
        check(prev is not None, "missing cool3 blocker")
        notes.append(dict(cause="cool3", s=s, e=e, blocker=prev,
                          source="add" if prev in added else "J", is_add=prev in added,
                          blocker_false=prev in combo.false, j_issued=True,
                          lost_hit=e not in combo.hit, lost_early=e in j.early-combo.early))
    blocked = {q["e"] for q in notes if q["cause"] == "cool3"}
    counts.update(zip(keys, map(len, (blocked, blocked & j.early, blocked-combo.hit.keys(),
                                     (blocked & j.early)-combo.early))))
    return counts, notes
