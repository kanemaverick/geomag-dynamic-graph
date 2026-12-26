"""R01 annual evaluation. Never reads upstream files or late years."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from conditional_alert.policy import (DEV, GRID, RULES, SHIFTS, START, VARIANTS, Clock, Forecast,
                    Invalid, Replay, actions, check, digest, event_set, fingerprint,
                    fit_wait, flag, formal_pair, freeze, j_effects, lack_of_support,
                    replay, stamp, support, validation_point)
from conditional_alert.ranking import SYSTEM_FIELDS, compare, paired_interval


@dataclass(frozen=True)
class History:
    fold: int
    split: str
    clock: Clock
    events: tuple
    gate: np.ndarray
    hist_hash: str | None
    a: Optional[np.ndarray] = None
    j: Optional[np.ndarray] = None
    a_legacy: Optional[np.ndarray] = None
    j_legacy: Optional[np.ndarray] = None
    missing_reason: str = ""

    def __post_init__(self):
        check(self.fold in DEV and self.split in ("validation", "evaluation"), "HIST split")
        check(self.clock.year == self.fold-(self.split == "validation"), "HIST fold")
        object.__setattr__(self, "events", tuple(sorted(event_set(self.clock, self.events))))
        object.__setattr__(self, "gate", freeze(flag(self.gate, self.clock.size, "gate")))
        if self.hist_hash is not None:
            fingerprint(self.hist_hash, "HIST")
        for key in ("a", "j", "a_legacy", "j_legacy"):
            raw = getattr(self, key)
            if raw is not None:
                check(self.hist_hash is not None, "missing HIST fingerprint")
                object.__setattr__(self, key, freeze(self.clock.raw(raw)))
        if self.split == "validation" and (self.j is None or self.j_legacy is None):
            check(bool(self.missing_reason), "missing validation J without reason")

    def verify(self, f: Forecast):
        check(self.split == f.source.split and self.clock.year == f.clock.year and
              self.clock.n == f.clock.n and self.clock.synthetic == f.clock.synthetic and
              np.array_equal(self.clock.eligible, f.clock.eligible), "HIST/FOLD key or eligibility")

    def vectors(self, rule):
        check(rule in RULES, "unknown rule")
        return (self.a_legacy, self.j_legacy) if rule == "merge24_legacy" else (self.a, self.j)

    def score(self, raw, rule):
        return replay(self.clock, self.events, self.gate, raw, rule)


@dataclass
class YearResult:
    fold: int
    synthetic: bool
    rows: list = field(default_factory=list)
    waits: list = field(default_factory=list)
    thresholds: list = field(default_factory=list)
    events: list = field(default_factory=list)
    false_changes: list = field(default_factory=list)
    attribution: list = field(default_factory=list)
    paired: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    wait_params: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)


def record_support(fold, blocks, w):
    rows = []
    for b in (*blocks, None):
        stats = w.stats if b is None else support([b])
        reasons = w.reasons if b is None else lack_of_support(stats)
        rows.append(dict(fold=f"F{fold}", b="pooled" if b is None else b.source.year,
                         fit_through=fold-2 if b is None else b.source.fit_through,
                         input_hash=w.training_hash if b is None else b.source.input_hash,
                         model_hash=digest(w.payload()) if b is None else b.source.model_hash,
                         fit_hash=None if b is None else b.source.fit_hash,
                         config_hash=None if b is None else b.source.config_hash,
                         **stats, support_check="|".join(reasons),
                         wait_status=w.status if b is None else "component_only"))
    return rows


def budget(s, independent):
    key, label = ("val11_", "budget_ok") if independent else ("val_combo_", "within_104_10")
    fields = ("raw", "issued", "false")
    if s is None:
        return dict.fromkeys([key+k for k in (*fields, label)])
    q = s.counts
    return {**{key+k: q[k] for k in fields}, key+label: q["raw"] <= 104 and q["false"] <= 10}


def identity(y, rule, variant, role, m, r, perturb, hist_hash, fold_hash, status="ok"):
    return dict(fold=f"F{y}", year=y, period="dev", rule=rule, variant=variant, role=role,
                model=variant if role == "baseline" else "J+11", m=m, r=r, perturb=perturb,
                hist_hash=hist_hash, fold_hash=fold_hash, status=status)


def put(result, row):
    check(set(row).issubset(SYSTEM_FIELDS), "unknown system field")
    result.rows.append({key: row.get(key) for key in SYSTEM_FIELDS})


def baseline_rows(out, hist, rule, fold_hash):
    reports = []
    for label, raw in zip(("A", "J"), hist.vectors(rule)):
        row = identity(hist.fold, rule, label, "baseline", None, None, "base",
                       hist.hist_hash, fold_hash)
        if raw is None:
            put(out, dict(row, status="invalid", fail_codes="missing_"+label, **denom(hist)))
            reports.append(None)
        else:
            report = hist.score(raw, rule)
            put(out, dict(row, **report.counts, raw_cap_ok=report.counts["raw"] <= 104))
            reports.append(report)
    return reports


def denom(h):
    return dict(n_events=len(h.events), n_hours=h.clock.size,
                n_eligible=int(h.clock.eligible.sum()))


def plans(rule):
    for m, r in GRID:
        for v in VARIANTS:
            role = ("candidate" if v == "main" else "diagnostic") if rule == "cool3" else "sensitivity"
            yield m, r, v, "base", role
        if rule == "cool3":
            for name in SHIFTS:
                if name != "base":
                    yield m, r, "main", name, "perturbation"


def invalid_rows(out, hist, rule, failure, fold_hash):
    for m, r, v, p, role in plans(rule):
        row = identity(hist.fold, rule, v, role, m, r, p, hist.hist_hash, fold_hash, "invalid")
        put(out, dict(row, **denom(hist), wait_status="invalid", fail_codes=failure))
    out.errors.append(dict(fold=f"F{hist.fold}", rule=rule, reason=failure))


def invalid_year(hist, failure, fold_hash=None):
    """Preserve available A/J, calendar and explicit NA on a broken dependency."""
    check(hist.split == "evaluation", "need evaluation denominator")
    out = YearResult(hist.fold, hist.clock.synthetic)
    for rule in RULES:
        baseline_rows(out, hist, rule, fold_hash)
        invalid_rows(out, hist, rule, failure, fold_hash)
    out.waits.append(dict(fold=f"F{hist.fold}", b="pooled", wait_status="invalid",
                          support_check=failure))
    return out


def _pair(out, key, main: Replay, ref: Replay, ref_name, gate):
    check(main.events == ref.events and main.rule == ref.rule, "pairing mismatch")
    y = out.fold
    fields = dict(key, ref=ref_name)
    d = {f"d_{name}": main.counts[name]-ref.counts[name] for name in
         ("early", "hits", "false", "issued", "raw", "raw_bad", "g_false", "other_false")}
    out.paired.append(dict(fields, **d, gained_early=len(main.early-ref.early),
                           lost_early=len(ref.early-main.early),
                           gained_hits=len(main.hit.keys()-ref.hit.keys()),
                           lost_hits=len(ref.hit.keys()-main.hit.keys()),
                           new_false=len(main.false-ref.false), gone_false=len(ref.false-main.false)))
    for e in sorted(main.events):
        current, previous = main.hit.get(e), ref.hit.get(e)
        if current == previous and main.first.get(e) == ref.first.get(e):
            continue
        out.events.append(dict(fields, e=e, crossing_utc=stamp(y, e),
                               ref_first_utc=stamp(y, ref.first.get(e)),
                               first_utc=stamp(y, main.first.get(e)),
                               ref_match_utc=stamp(y, previous), match_utc=stamp(y, current),
                               ref_lead=None if previous is None else e-previous,
                               lead=None if current is None else e-current,
                               d_early=int(e in main.early)-int(e in ref.early),
                               d_hit=int(current is not None)-int(previous is not None)))
    for t in sorted(main.false ^ ref.false):
        out.false_changes.append(dict(fields, t=t, issue_utc=stamp(y, t),
                                      change="new" if t in main.false else "gone",
                                      gate=bool(gate[t-START])))


def _trace(out, key, current, action, attrs):
    for note in attrs:
        out.attribution.append(dict(key, **note, j_utc=stamp(out.fold, note["s"]),
                                    crossing_utc=stamp(out.fold, note["e"]),
                                    blocker_utc=stamp(out.fold, note["blocker"])))
    for t in sorted(current.raw):
        out.actions.append(dict(key, t=t, issue_utc=stamp(out.fold, t),
                                source="add" if action.added[t-START] else "J",
                                issued=t in current.issued, false=t in current.false,
                                raw_bad=t in current.bad))


def assess_year(fold: int, blocks, val: Forecast, test: Forecast, vh: History, th: History,
                *, model_point=None):
    """One development fold, or explicit invalid placeholders. No rank across partial years."""
    check(fold in DEV and th.fold == fold and th.split == "evaluation", "wrong evaluation HIST")
    blocks = tuple(blocks)
    try:
        formal_pair(fold, val, test)
        check(vh.fold == fold, "wrong validation HIST")
        vh.verify(val)
        th.verify(test)
        wait = fit_wait(fold, blocks)
        vv, vt = wait.predict(val), wait.predict(test)
        point = validation_point(val, vh.events, vh.gate)
        if model_point is None:
            check(test.clock.synthetic, "missing model operating point")
        else:
            check(point.c == model_point["c"] and all(
                point.report.counts[k] == model_point[k] for k in ("raw", "issued", "false", "early", "hits")),
                "model validation c or budget mismatch")
        if not test.clock.synthetic:
            check(not blocks[0].synthetic, "synthetic fit")
    except (Invalid, FloatingPointError, KeyError) as err:
        return invalid_year(th, str(err), test.source.input_hash)

    out = YearResult(fold, th.clock.synthetic)
    out.wait_params = wait.payload()
    out.waits = record_support(fold, blocks, wait)
    out.thresholds = [dict(fold=f"F{fold}", year=fold-1, **t, chosen=t["c"] == point.c,
                           reason=point.status) for t in point.trials]
    out.provenance = dict(fold=f"F{fold}", validation=vars(val.source),
                          evaluation=vars(test.source), forward=[vars(b.source) for b in blocks],
                          wait_hash=digest(out.wait_params), hist_eval=th.hist_hash,
                          hist_val=vh.hist_hash, missing_val_j_reason=vh.missing_reason)
    c = point.c
    val11 = budget(point.report, True)
    for rule in RULES:
        a, j = baseline_rows(out, th, rule, test.source.input_hash)
        if a is None or j is None:
            invalid_rows(out, th, rule, "missing_hist_baseline", test.source.input_hash)
            continue
        j_eval = th.vectors(rule)[1]
        j_val = vh.vectors(rule)[1]
        cache = {}
        for m, r, v, p, role in plans(rule):
            # Score the same-year noV counterfactual on a fresh timeline.
            if (m, r) not in cache:
                saved = {}
                for name in VARIANTS:
                    act = actions(test, j_eval, vt, c, m, r, name)
                    saved[name] = (act, th.score(act.raw, rule))
                cache[m, r] = saved
            saved = cache[m, r]
            if p == "base":
                act, current = saved[v]
                counter = saved["noV"][1]
            else:
                act = actions(test, j_eval, vt, c, m, r, v, p)
                current = th.score(act.raw, rule)
                counter = None
            if wait.status == "no_wait_support" and v == "main" and p == "base":
                check(current.raw == counter.raw and current.issued == counter.issued,
                      "V=0 and noV differ")
            val_combo = None
            if j_val is not None:
                val_act = actions(val, j_val, vv, c, m, r, v, p)
                # The 104/10 validation comparison is always against cool3.
                val_combo = vh.score(val_act.raw, "cool3")
            attrs, notes = j_effects(j, current, act)
            delta = compare(current.counts, a.counts, j.counts,
                            counter.counts if v == "main" and counter is not None else None)
            if j_val is None:
                delta["fail_codes"] = "|".join(filter(None, [delta["fail_codes"],
                                                              "val_combo_NA/"+vh.missing_reason]))
            row = identity(fold, rule, v, role, m, r, p, th.hist_hash, test.source.input_hash)
            put(out, dict(row, c=c, wait_status=wait.status, **val11,
                          **budget(val_combo, False), **current.counts, **attrs, **delta))
            key = dict(year=fold, rule=rule, variant=v, perturb=p, m=m, r=r)
            if p == "base":
                _trace(out, key, current, act, notes)
                _pair(out, key, current, j, "J", th.gate)
                if v == "main":
                    _pair(out, key, current, a, "A", th.gate)
                    for name in VARIANTS[1:]:
                        _pair(out, key, current, saved[name][1], name, th.gate)
    return out


def uncertainty(results):
    """Use only the complete annual pairs. No station or late-period inference."""
    by_key = {}
    for result in results:
        for row in result.paired:
            if row["rule"] != "cool3" or row["variant"] != "main":
                continue
            key = (row["m"], row["r"], row["ref"])
            group = by_key.setdefault(key, {})
            check(row["year"] not in group, "duplicate paired year")
            group[row["year"]] = row
    records = []
    for (m, r, ref), group in sorted(by_key.items()):
        for metric in ("d_early", "d_hits", "d_false", "d_raw_bad"):
            ok = set(group) == set(DEV)
            interval = (paired_interval({y: q[metric] for y, q in group.items()}) if ok else
                        dict.fromkeys(("net", "loo_min", "q025", "q975", "draws", "seed")))
            records.append(dict(m=m, r=r, ref=ref, metric=metric, complete=ok, **interval))
    return records
