"""Fixed R01 objectives. All quantities are double precision, without class resampling."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp

from .inputs import LX, Invalid, Training, finite, masked, require

DF = 5.
LOG_T = 0.5 * np.log(DF * np.pi) + gammaln(DF / 2) - gammaln((DF + 1) / 2)
FLOOR = .05
HAZARD_L2 = 10.
DIRECT_C = .1
NAMES = ("six", "binary", "weighted")
DIRECT_LABELS = ("-1", "0", "1", "2", "3-4", "later")
OPT = dict(maxiter=1000, gtol=1e-8, ftol=1e-14, maxls=40)
GRAD_LIMIT = 1e-5


def _failed(name, status, reason, support, attempts=None):
    return dict(name=name, status=status, reason=reason, support=support,
                attempts=attempts or [], params=None)


def _minimize(name, fn, initial, n, support, *, summed, **extra):
    """Apply the gradient criterion per fitted row, retaining both stop reports."""
    trials = []
    x = np.asarray(initial, dtype="f8")
    divisor = n if summed else 1

    def objective(p):
        finite(p)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            loss, grad = fn(p)
        finite(loss, grad)
        return float(loss), grad

    try:
        for i in range(2):
            res = minimize(objective, x, method="L-BFGS-B", jac=True, options=OPT)
            x = np.asarray(res.x, dtype="f8")
            finite(res.fun, res.jac, x)
            loss, grad = objective(x)
            norm = float(np.max(np.abs(grad)))
            trials.append(dict(attempt=i + 1, n=int(n), sum_objective=summed, loss=loss,
                               steps=int(res.nit), evaluations=int(res.nfev),
                               optimizer_success=bool(res.success), stop=str(res.message),
                               grad_inf=norm, checked_grad_inf=norm / divisor))
            if res.success and norm / divisor <= GRAD_LIMIT:
                return dict(name=name, status="ok", reason="", support=support,
                            attempts=trials, params=x.tolist(), **extra)
        reason = "nonconvergence"
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
    return _failed(name, "invalid", reason, support, trials)


def student_parts(p, x, L):
    mu = p[0] + x @ p[1:50]
    k = p[50] + L @ p[51:]
    return mu, FLOOR + np.logaddexp(0., k), k


def student_loss(p, x, L, y):
    mu, s, k = student_parts(p, x, L)
    u = (y - mu) / s
    den = DF + u * u
    loss = LOG_T + np.mean(np.log(s) + .5 * (DF + 1.) * np.log1p(u * u / DF))
    beta, gamma = p[1:50], p[51:]
    penalty = .01 * beta @ beta + .05 * gamma @ gamma
    dmu = -(DF + 1.) * u / den / s / len(y)
    dk = (1. - (DF + 1.) * u * u / den) / s * expit(k) / len(y)
    grad = np.r_[dmu.sum(), x.T @ dmu + .01 * beta, dk.sum(), L.T @ dk + .05 * gamma]
    return loss + .5 * penalty, grad


def fit_student(data, x):
    y = (data.Z - data.v.D) / 10.
    n = len(y)
    crossed = data.Z <= -50
    support = dict(n=n, crossed=int(crossed.sum()), crossed_events=data.events(crossed),
                   tail_unsupported=not bool(crossed.any()))
    if n < 500 or np.var(y) == 0. or np.ptp(y) == 0.:
        return _failed("student", "insufficient_fit", "n<500" if n < 500 else "constant y", support)
    a = np.median(y)
    initial_scale = max(.10, np.median(np.abs(y - a)))
    h = initial_scale - FLOOR
    d = h + np.log(-np.expm1(-h))  # stable inverse softplus
    start = np.r_[a, np.zeros(49), d, np.zeros(3)]
    return _minimize("student", lambda p: student_loss(p, x, data.v.L, y), start,
                     n, support, summed=False, init=[float(a), float(initial_scale)])


def standardized(values, center, scale):
    return np.divide(values - center, scale, out=np.zeros_like(values, dtype="f8"),
                     where=scale >= 1e-8)


def hazard_rows(data: Training, x):
    """Only original Z>-50 rows determine the Z and delta scales. j stops at first e."""
    ok = data.Z > -50
    lead = data.lead[ok]
    values = np.column_stack((data.Z[ok], data.Z[ok] - data.v.D[ok]))
    center, scale = values.mean(0), values.std(0, ddof=0)
    zd = standardized(values, center, scale)
    i, j = np.nonzero(np.arange(5) <= lead[:, None])
    y = (lead[i] == j).astype("f8")
    # [a,d1...d4,Lx(12),c1,c2,g1,g2]. Never advance X with horizon.
    design = np.column_stack((np.ones(len(j)), j[:, None] == np.arange(1, 5),
                              x[ok][:, LX][i], zd[i], ((j - 2.) / 2.)[:, None] * zd[i]))
    return design, y, j, center, scale


def logistic_loss(p, design, y, weights, strength):
    score = design @ p
    # y is 0/1. This form also avoids loss of precision for large positive scores.
    sign = 1. - 2. * y
    loss = weights @ np.logaddexp(0., sign * score) + .5 * strength * (p[1:] @ p[1:])
    grad = design.T @ (weights * sign * expit(sign * score))
    grad[1:] += strength * p[1:]
    return loss, grad


def fit_hazard(data, x):
    ok = data.Z > -50
    support = dict(original_rows=int(ok.sum()), events=data.events(ok & (data.lead <= 4)))
    support["sparse"] = 5 <= support["events"] <= 9
    if not ok.any():
        return _failed("hazard", "insufficient_events", "no risk rows", support)
    design, y, j, center, scale = hazard_rows(data, x)
    positive = np.bincount(j[y == 1], minlength=5)
    support.update(n=len(j), by_horizon=np.bincount(j, minlength=5).tolist(),
                   positives=positive.tolist(), unsupported=np.flatnonzero(positive == 0).tolist())
    if np.ptp(y) == 0. or support["events"] < 5:
        why = "single class" if np.ptp(y) == 0. else "<5 distinct reachable events"
        return _failed("hazard", "insufficient_events", why, support)
    weights = np.ones_like(y)
    return _minimize("hazard", lambda p: logistic_loss(p, design, y, weights, HAZARD_L2),
                     np.zeros(design.shape[1]), len(j), support, summed=True,
                     center=center.tolist(), scale=scale.tolist())


def softmax_loss(flat, design, classes):
    p = flat.reshape(6, design.shape[1])
    score = design @ p.T
    i = np.arange(len(classes))
    log_p = score - logsumexp(score, axis=1, keepdims=True)
    loss = -log_p[i, classes].sum() + .5 / DIRECT_C * np.sum(p[:, 1:] ** 2)
    diff = np.exp(log_p)
    diff[i, classes] -= 1.
    grad = diff.T @ design
    grad[:, 1:] += p[:, 1:] / DIRECT_C
    return loss, grad.ravel()


def direct_weights(lead, name):
    weights = np.ones(len(lead), dtype="f8")
    if name == "weighted":
        weights[lead == 0] = 6.
        weights[(lead == 1) | (lead == 2)] = 12.
    return weights / weights.mean()


def fit_direct(data, x, name):
    require(name in NAMES, "unexpected classifier")
    n, lead = len(x), data.lead
    design = np.column_stack((np.ones(n), x))
    support = dict(n=n)
    if name == "six":
        classes = np.searchsorted([-1, 0, 1, 2, 4, 99], lead)
        counts = np.bincount(classes, minlength=6)
        events = [data.events(classes == k) for k in range(5)]
        support.update(counts=counts.tolist(), events=events, categories=list(DIRECT_LABELS))
        if min(counts) == 0 or min(events) < 5:
            missing = [k for k in range(6) if counts[k] == 0 or (k < 5 and events[k] < 5)]
            return _failed(name, "insufficient_events", "missing or <5 distinct events: " +
                           ",".join(DIRECT_LABELS[k] for k in missing), support)
        return _minimize(name, lambda p: softmax_loss(p, design, classes),
                         np.zeros(6 * design.shape[1]), n, support, summed=True)
    positive = (lead >= 0) & (lead <= 2)
    support.update(events=data.events(positive), positives=int(positive.sum()))
    if positive.all() or not positive.any() or support["events"] < 5:
        return _failed(name, "insufficient_events", "single class or <5 distinct events", support)
    weights = direct_weights(lead, name)
    y = positive.astype("f8")
    return _minimize(name, lambda p: logistic_loss(p, design, y, weights, 1. / DIRECT_C),
                     np.zeros(design.shape[1]), n, support, summed=True)


def fit_components(data: Training, view: str, *, references=True):
    """Fit once per view/cutoff. Reference failure does not invalidate either stage."""
    x = masked(data.v.x, view)
    results = {"view": view}
    objectives = {"student": fit_student, "hazard": fit_hazard}
    if references:
        objectives.update({key: fit_direct for key in NAMES})
    for key, fit in objectives.items():
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                results[key] = fit(data, x, key) if key in NAMES else fit(data, x)
        except (ArithmeticError, Invalid, np.linalg.LinAlgError) as exc:
            results[key] = _failed(key, "invalid", str(exc), {"n_input": len(x)})
    return results
