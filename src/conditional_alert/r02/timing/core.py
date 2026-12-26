"""Logistic prediction with a shared parameter vector across arrival times."""
from __future__ import annotations

import numpy as np
from . import station as f

CFG = {
  "w": [0, 4, 6, 9, 14, 16, 22],
  "m": [43, 44, 45, 46, 47, 48],
  "s": [25, 27, 29, 41],
  "ridge": 10,
  "max_steps": 60,
  "gradient_tol": 0.000001,
  "chunk": 2048,
  "seed": 42,
  "arms": ["M", "S_now", "S_pair", "S_robust", "N_pair"],
  "scenarios": ["on", "late1", "out3"],
  "train_weights": [0.5, 0.5]
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


W, M, S = [tuple(CFG[key]) for key in ("w", "m", "s")]
R = tuple(f.S_IDX.index(s) for s in S)
ARMS, SCENARIOS = CFG["arms"], CFG["scenarios"]
need(M == f.M_IDX and set(W) <= set(f.W_IDX) and len(W + M + S) == 17, "layout")


def scaled(raw, slots, params):
    center, sd, locked, fill = (np.asarray(params[key])[list(slots)] for key in ("center","std","locked","fill"))
    z = (np.where(np.isfinite(raw), raw, fill) - center) / np.where(locked, 1., sd)
    z[:, locked] = 0.
    return z.clip(-8., 8.)


def quality(coverage, size):
    current, changes = coverage[:, ::2], coverage[:, 1::2]
    band_mean = current - (2/3)*changes
    need(np.isfinite(coverage).all() and (band_mean >= -1e-12).all() and
         (band_mean <= 1.+1e-12).all(), "coverage fraction")
    return (band_mean[:, size > 0].mean(1).clip(0., 1.) if (size > 0).any()
            else np.zeros(len(coverage)))


def make_views(year, t, x, mask, sta, params, *, stress):
    """Shift the complete observation clock, never a filtered set of rows."""
    n = len(sta["time"])
    station_hour = t-1
    need(np.array_equal(t, np.arange(61, n-2)) and np.array_equal(mask["station_h"], station_hour),
         "issue clock")
    lat, sel = sta["mlat"], sta["main"]
    valid = np.isfinite(sta["delta"])
    need(np.array_equal(sel, mask["selected"]) and np.array_equal(sel, params["selected"]) and
         np.array_equal(valid, sta["valid"]) and np.array_equal(valid, mask["station_valid"]) and
         not valid[:, ~sel].any() and not valid[0].any() and not np.isinf(sta["delta"]).any(),
         "network or mask")
    need(x.shape == (len(t),49) and np.isfinite(x).all() and (abs(x) <= 8).all(), "finite standardized inputs")
    hours = np.arange(59, n-3)
    cov, sizes, _ = f.coverage_features(valid, lat, sel, hours)
    need(np.array_equal(sizes, mask["band_n"]) and np.array_equal(cov[1:], mask["coverage"])
         and np.array_equal(scaled(cov[1:], M, params), x[:, M]), "coverage disagreement")
    # Row t=61 late uses differences 57, 58, 59. No padding or annual wrap.
    head = f.station_response(sta["delta"][None,57:60,:], lat)[:, R]
    value = np.vstack((scaled(head, S, params), x[:, S]))
    support = np.vstack((np.isfinite(head), mask["response_valid"][:, R]))
    support &= ~np.asarray(params["locked"])[list(S)]
    value[~support] = 0.
    q = quality(cov, sizes)
    noise = np.random.Generator(np.random.PCG64(np.random.SeedSequence([CFG["seed"],year])))
    fake = noise.standard_normal((n, len(S)))[hours]
    fake[~support] = 0.
    mc = scaled(cov, M, params)
    out = {}
    for key, take in (("on",slice(1,None)), ("late1",slice(None,-1))):
        out[key] = dict(w=x[:, W], m=mc[take], s=value[take], q=q[take,None], noise=fake[take],
                        valid=support[take], h=hours[take])
    if stress:
        zeros = np.zeros((len(t),len(S)))
        out["out3"] = dict(w=x[:, W], m=scaled(np.zeros((len(t),len(M))), M, params), s=zeros,
                           q=np.zeros((len(t),1)), noise=zeros, valid=zeros.astype(bool),
                           h=np.full(len(t), -1))
    need(np.array_equal(out["late1"]["h"], t-2) and np.array_equal(out["on"]["h"], t-1), "late hours")
    return out


def design(view, arm, rows=slice(None)):
    need(arm in ARMS, "unregistered model")
    values = view["s"][rows]
    if arm == "M":
        values = np.zeros_like(values)
    elif arm in ("S_robust","N_pair"):
        values = (values if arm == "S_robust" else view["noise"][rows]) * view["q"][rows]
    return np.column_stack((np.ones(len(values)), view["w"][rows], view["m"][rows], values))


def blocks(annual, arm):
    for item in annual:
        for i in range(0, len(item["y"]), CFG["chunk"]):
            s = slice(i, i + CFG["chunk"])
            rows, y = item["rows"][s], item["y"][s]
            for clock, weight in zip(("on", "late1"), (1., 0.) if arm=="S_now" else CFG["train_weights"]):
                if weight:
                    yield design(item["views"][clock], arm, rows), y, weight


def objective(theta, annual, arm, derivatives=True):
    ridge = CFG["ridge"]
    obj = 0.5 * ridge * (theta[1:] @ theta[1:])
    g = ridge * theta
    g[0] = 0.
    h = np.eye(len(theta))*ridge
    h[0,0] = 0.
    for x, y, weight in blocks(annual, arm):
        z = x @ theta
        obj += weight * np.logaddexp(0., np.where(y, -z, z)).sum()
        if derivatives:
            prob = np.exp(-np.logaddexp(0., -z))
            g += weight * (x.T @ (prob-y))
            h += weight * ((x.T * (prob*(1.-prob))) @ x)
    return float(obj), g, h


class FitFailure(Exception):
    pass


def fit(annual, arm):
    n = sum(len(item["y"]) for item in annual)
    pos = sum(int(item["y"].sum()) for item in annual)
    if not 0 < pos < n:
        raise FitFailure("missing class")
    theta = np.zeros(1+len(W+M+S))
    theta[0] = np.log(pos/(n-pos))
    for step in range(CFG["max_steps"]+1):
        loss, g, h = objective(theta, annual, arm)
        error = float(np.max(np.abs(g)))
        if not np.isfinite(error+loss):
            raise FitFailure("nonfinite objective")
        if error <= CFG["gradient_tol"]:
            return dict(beta=theta.tolist(), steps=step, objective=loss, max_abs_gradient=error,
                        n=n, n_pos=pos, arm=arm)
        if step == CFG["max_steps"]:
            break
        try:
            direction = np.linalg.solve(h, g)
        except np.linalg.LinAlgError as e:
            raise FitFailure("singular Hessian") from e
        for halve in range(30):
            rate = 0.5**halve
            proposed = theta - rate*direction
            candidate = objective(proposed, annual, arm, derivatives=False)[0]
            if candidate <= loss - 1e-4*rate*(g @ direction) + 1e-12:
                theta = proposed
                break
        else:
            raise FitFailure("line search")
    raise FitFailure("iteration limit")


def score(view, model):
    z = design(view, model["arm"]) @ np.asarray(model["beta"])
    s = np.exp(-np.logaddexp(0., -z))
    need(np.isfinite(s).all() and (s >= 0.).all() and (s <= 1.).all(), "invalid model probability")
    return s


def from_observations(year, visible, delta, mlat, selected, scaling, *, stress=True):
    """Adapt visible driver columns and complete hourly same-year station differences.

    scaling contains fit-only center, std and locked for 6 coverage and 4 response
    columns, plus the Boolean station selection used to fit them.
    """
    delta = np.asarray(delta, dtype=float)
    selected = np.asarray(selected)
    lat = np.asarray(mlat, dtype=float)
    visible = np.asarray(visible, dtype=float)
    need(delta.ndim == 2 and len(delta) >= 64 and selected.dtype == bool
         and lat.shape == selected.shape == (delta.shape[1],)
         and np.isfinite(lat).all() and (abs(lat) <= 90).all(), "station layout")
    t = np.arange(61, len(delta)-2, dtype=np.int32)
    need(visible.shape == (len(t),len(W)) and np.isfinite(visible).all()
         and (abs(visible) <= 8).all(), "standardized driver columns")
    sel = np.asarray(scaling["selected"])
    need(sel.dtype == bool and np.array_equal(sel,selected), "station selection changed")
    params = dict(selected=sel, fill=np.zeros(49))
    for name in ("center","std","locked"):
        values = np.asarray(scaling[name])
        need(values.shape == (len(M+S),), "scaling dimensions")
        if name == "locked":
            need(values.dtype == bool, "locked must be a Boolean mask")
        else:
            need(np.isfinite(values).all(), "invalid scaling")
        block = np.zeros(49, dtype=bool if name=="locked" else float)
        block[list(M+S)] = values
        params[name] = block
    need(np.all(params["std"][list(M+S)][~np.asarray(scaling["locked"])] > 0),
         "zero scale in active column")
    valid = np.isfinite(delta)
    need(not np.isinf(delta).any() and not valid[:,~sel].any() and not valid[0].any(),
         "missing entries must be NaN, including the first row and excluded stations")
    cov, sizes, _ = f.coverage_features(valid,lat,sel,t-1)
    raw = np.empty((len(t),len(f.S_IDX)))
    for i in range(0,len(t),1024):
        rows = slice(i,i+1024)
        window = delta[t[rows,None] - np.array([3,2,1])]
        raw[rows] = f.station_response(window,lat)
    x = np.zeros((len(t),49))
    x[:,W] = visible
    x[:,M] = scaled(cov,M,params)
    x[:,S] = scaled(raw[:,R],S,params)
    mask = dict(station_h=t-1, selected=sel, station_valid=valid, band_n=sizes,
                coverage=cov, response_valid=np.isfinite(raw))
    sta = dict(time=np.arange(len(delta)), delta=delta, mlat=lat, main=sel, valid=valid)
    return make_views(year,t,x,mask,sta,params,stress=stress)


def training_block(views, eligible, early):
    """One fit year. Each row has a single target irrespective of clock count."""
    eligible, early = np.asarray(eligible), np.asarray(early)
    n = len(views["on"]["w"])
    need(eligible.dtype == early.dtype == bool and eligible.shape == early.shape == (n,),
         "aligned Boolean eligibility and early target required")
    # t ends at n_hours-3. Exclude the two rows without complete four-hour follow-up.
    rows = np.flatnonzero(eligible & (np.arange(n) < n-2))
    return dict(views=views, rows=rows, y=early[rows])
