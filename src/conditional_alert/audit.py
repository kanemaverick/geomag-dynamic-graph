"""Offline checks. No fitting and no access to HIST, J or wait-policy outputs."""
from __future__ import annotations

import numpy as np
from scipy.special import beta, stdtr, stdtrit

from .fit import DF, LOG_T
from .inputs import LEADS, finite, require
from .predict import MASS


def crps_t(loc, scale, truth):
    """CRPS in nT. Subtract the half mean pair distance of standard t(5)."""
    finite(loc, scale, truth)
    require((scale > 0).all(), "invalid scale")
    u = (truth - loc) / scale
    pdf = np.exp(-LOG_T - .5 * (DF + 1.) * np.log1p(u * u / DF))
    half_gini = (2 * np.sqrt(DF) / (DF - 1.) * beta(.5, DF - .5)
                 / beta(.5, DF / 2.) ** 2)
    result = scale * (u * (2 * stdtr(DF, u) - 1.) +
                      2. * pdf * (DF + u * u) / (DF - 1.) - half_gini)
    finite(result)
    return result


def z_metrics(out, Z, eligible):
    y = Z[eligible]
    if not len(y):
        return dict(n=0, mae_Z=None, crps_Z=None, coverage90=None, brier_R=None)
    loc, scale, R = (out[k][eligible] for k in ("location", "scale", "R"))
    err = np.abs(loc - y)
    scores = crps_t(loc, scale, y)
    return dict(n=len(y), mae_Z=float(err.mean()), crps_Z=float(scores.mean()),
                coverage90=float(np.mean(err <= stdtrit(DF, .95) * scale)),
                brier_R=float(np.mean((R - (y <= -50)) ** 2)))


def _clock(t, eligible, score):
    require(t.ndim == 1 and t.shape == eligible.shape == score.shape and len(t) and
            eligible.dtype.kind == "b" and t.dtype.kind in "iu" and
            t[0] == 61 and (np.diff(t) == 1).all(), "not a complete issue clock")
    finite(score)
    require(((score >= 0.) & (score <= 1. + 1e-10)).all(), "invalid decision score")


def _actions(t, eligible, score, c):
    raw = eligible & (score > 0.) & (score >= c)
    issued = np.zeros_like(eligible)
    last = -3
    for i in np.flatnonzero(raw):
        if t[i] - last >= 3:
            issued[i] = True
            last = t[i]
    return raw, issued


def select_threshold(t, eligible, score, lead):
    """Validation only. Record rejected ties and the disabled option as well."""
    _clock(t, eligible, score)
    require(lead.shape == score.shape and np.isin(lead, LEADS).all(), "bad lead")
    candidates = np.unique(score[eligible & (score > 0.)])[::-1][:104]
    early = (lead == 1) | (lead == 2)
    hits = early | (lead == 0)
    opportunities = int(np.sum(eligible & early))
    table = []
    for c in [np.inf, *candidates]:
        raw, issued = _actions(t, eligible, score, c)
        false = int((issued & ~hits).sum())
        table.append(dict(c="+inf" if np.isinf(c) else float(c),
                          raw=int(raw.sum()), issued=int(issued.sum()),
                          early=int((issued & early).sum()), hits=int((issued & hits).sum()),
                          false=false, budget_ok=bool(raw.sum() <= 104 and false <= 10)))

    def rank(row):
        return (row["early"], row["hits"], -row["false"], -row["raw"], float(row["c"]))

    allowed = [r for r in table if r["budget_ok"]]
    reason = ("no_opportunity" if not opportunities else "no_positive_score" if not len(candidates)
              else "no_feasible_trigger" if len(allowed) == 1 else "")
    best = table[0] if reason else max(allowed, key=rank)
    return dict(selected=best, candidates=table, opportunities=opportunities,
                reason=reason or ("disabled_wins" if best is table[0] else ""))


def quadrature_audit(t, eligible, main, check, c):
    """At a frozen main threshold. Never tune on the 64-point result."""
    c = float(c)
    require(c > 0., "invalid threshold")
    differences = {}
    for key in (*MASS, "E", "H", "F", "U"):
        finite(main[key], check[key])
        differences[key] = float(np.max(np.abs(main[key] - check[key])))
    actions = []
    for out in (main, check):
        _clock(t, eligible, out["E"])
        actions.append(_actions(t, eligible, out["E"], c))
    raw, issue = (t[x != y].tolist() for x, y in zip(*actions))
    return dict(max_abs=differences, max_mass_abs=max(differences[k] for k in MASS),
                c="+inf" if np.isinf(c) else c, raw_changed=raw, issued_changed=issue)
