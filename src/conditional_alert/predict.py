"""R01 inference. No call in this module accepts labels, truth or later covariates."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, softmax, stdtr, stdtrit

from .fit import DF, NAMES, standardized, student_parts
from .inputs import LX, M, TOL, W, Invalid, Visible, finite, masked, require

MASS = ("R", "p0", "p1", "p2", "p3", "p4", "remaining")
VISIBLE = ("D", "dst6", "bz", "coupling")


def check_probability(m):
    m = np.asarray(m, dtype="f8")
    require(m.ndim == 2 and m.shape[1] > 1, "invalid probabilities")
    finite(m)
    err = np.abs(m.sum(axis=1) - 1.)
    bad = np.flatnonzero((err > TOL) | (m < -TOL).any(1) | (m > 1. + TOL).any(1))
    if bad.size:
        raise Invalid(f"probability mass invalid at row {bad[0]}")
    return float(err.max(initial=0.))


def _params(component, key, size):
    part = component[key]
    require(part["name"] == key and part["status"] == "ok", key + " unavailable")
    p = np.asarray(part["params"], dtype="f8")
    require(p.shape == (size,), "bad parameter dimension")
    finite(p)
    return p


def location_scale(component, v):
    p = _params(component, "student", 54)
    mu, s, _ = student_parts(p, masked(v.x, component["view"]), v.L)
    loc, scale = v.D + 10. * mu, 10. * s
    finite(loc, scale)
    require((scale >= .5).all(), "Student scale below floor")
    return loc, scale


def _conditional(p, center, scale, lx, D, z):
    """Average mutually exclusive first-event masses, including survival past t+4."""
    require((z > -50.).all(), "illegal conditional Z")
    finite(z)
    zs = standardized(z, center[0], scale[0])
    ds = standardized(z - D[:, None], center[1], scale[1])
    main = (p[0] + lx @ p[5:17])[:, None] + p[17] * zs + p[18] * ds
    interaction = p[19] * zs + p[20] * ds
    survivor = np.ones_like(z)
    out = np.empty((len(z), 6))
    for j in range(5):
        logit = main + (0. if j == 0 else p[j]) + (j - 2.) / 2. * interaction
        finite(logit)
        out[:, j] = (survivor * expit(logit)).mean(axis=1)
        survivor *= expit(-logit)
    out[:, 5] = survivor.mean(axis=1)
    check_probability(out)
    return out


def _integrate(loc, scale, lx, D, hazard, points):
    """Use survival and inverse survival directly, including when cdf rounds to 1."""
    require(points in (1, 32, 64), "only conditional median, 32, or 64 points")
    p = _params(hazard, "hazard", 21)
    center = np.asarray(hazard["hazard"]["center"], dtype="f8")
    sd = np.asarray(hazard["hazard"]["scale"], dtype="f8")
    require(sd.shape == center.shape == (2,) and (sd >= 0).all(), "bad Z scales")
    finite(center, sd)
    boundary = (-50. - loc) / scale
    q = stdtr(DF, -boundary)  # survival, never subtract cdf from 1
    mass = np.zeros((len(loc), 7))
    mass[:, 0] = np.where(q == 0., 1., stdtr(DF, boundary))
    indices = np.flatnonzero(q > 0.)
    mid = (np.arange(points) + .5) / points
    for start in range(0, len(indices), 1024):
        rows = indices[start:start + 1024]
        sf = q[rows, None] * mid
        require((sf > 0).all() and (sf < 1).all(), "conditional tail underflow")
        z = loc[rows, None] - scale[rows, None] * stdtrit(DF, sf)
        conditional = _conditional(p, center, sd, lx[rows], D[rows], z)
        mass[rows, 1:] = q[rows, None] * conditional
    check_probability(mass)
    return mass


def predict(first: dict, second: dict, v: Visible, *, points=32, risk_visible=None):
    """A single entry for W/W, 00, 10, 01, 11, matched controls and the median reference.

    risk_visible only differs when the caller supplies the S/N control. Never pass a true Z.
    """
    require(type(v) is Visible, "Visible required")
    r = v if risk_visible is None else risk_visible
    require(type(r) is Visible, "Visible risk features required")
    if r is not v:
        require(np.array_equal(v.D, r.D) and np.array_equal(v.L, r.L) and
                np.array_equal(v.x[:, W + M], r.x[:, W + M]), "control altered W/M or D")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        loc, scale = location_scale(first, v)
        lx = masked(r.x, second["view"])[:, LX]
        mass = _integrate(loc, scale, lx, v.D, second, points)
    out = dict(zip(MASS, mass.T, strict=True))
    E = out["p1"] + out["p2"]
    H = out["p0"] + E
    out.update(E=E, H=H, F=out["p3"] + out["p4"], U=E + .25 * H - .50 * (1. - H),
               location=loc, scale=scale)
    finite(*out.values())
    return out


def predict_direct(component: dict, v: Visible, name: str):
    """Binary probabilities target H only. Six-way '3-4' has no identifiable p3/p4."""
    require(name in NAMES and type(v) is Visible, "unsupported direct reference")
    design = np.column_stack((np.ones(len(v.D)), masked(v.x, component["view"])))
    if name == "six":
        p = _params(component, name, 300).reshape(6, 50)
        score = design @ p.T
        finite(score)
        probs = softmax(score, axis=1)
        check_probability(probs)
        R, p0, p1, p2, F, remaining = probs.T
        return dict(R=R, p0=p0, p1=p1, p2=p2, F=F, remaining=remaining,
                    E=p1 + p2, H=p0 + (p1 + p2))
    logits = design @ _params(component, name, 50)
    finite(logits)
    H = expit(logits)
    check_probability(np.column_stack((H, 1. - H)))
    return {"H": H}
