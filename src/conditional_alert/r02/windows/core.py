"""Numerical core for direct first-crossing probabilities from visible features."""

from __future__ import annotations

import json

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from .config import PARAMETERS, SKLEARN_VERSION

# Column numbers in the original 49-column array, never in a compacted view.
W = (*range(25), *range(35, 39))
M = tuple(range(43, 49))
S = (*range(25, 35), *range(39, 43))
MASS = ("R", "p0", "E", "F", "remaining")
LEAD = (-1, 0, 1, 2, 3, 4, 99)
TOL = 1e-10


class Invalid(ValueError):
    """The supplied arrays or model violate the numerical assumptions."""


class Insufficient(Invalid):
    """At least one class lacks the necessary training support."""


def check(ok, msg):
    if not ok:
        raise Invalid(msg)


def config():
    check(sklearn.__version__ == SKLEARN_VERSION,
          f"Expected scikit-learn {SKLEARN_VERSION}, found {sklearn.__version__}")
    return {"parameters": PARAMETERS}


def outcomes(lead):
    """Map signed event offsets to the five classes in MASS order."""
    lead = np.asarray(lead)
    check(lead.ndim == 1 and lead.dtype.kind == "i" and np.isin(lead, LEAD).all(),
          "bad lead")
    return np.searchsorted([-1, 0, 2, 4, 99], lead).astype("i4")


def support(year, t, lead):
    """Count unique events per window using sorted (year, hour) keys."""
    y = outcomes(lead)
    check(year.shape == t.shape == lead.shape and year.dtype.kind == t.dtype.kind == "i",
          "bad keys")
    clock = year.astype("i8") * 10000 + t
    check((np.diff(clock) > 0).all(), "duplicate or unordered train keys")
    events = clock + lead
    counts = np.bincount(y, minlength=5)
    unique = [int(np.unique(events[y == k]).size) for k in range(4)]
    status = (
        "insufficient_events" if not counts[4] or min(unique) < 5
        else "sparse" if min(unique) < 10 else "ok"
    )
    return dict(n=len(t), counts=counts.tolist(), events=unique, status=status)


def validate_x(x):
    check(x.ndim == 2 and x.shape[1] == 49 and x.dtype == np.dtype("float64")
          and len(x) > 0 and x.min() >= -8. and x.max() <= 8.,
          "expected standardized X[N,49]")


def pseudo_raw(year, t, mask):
    """Generate a full UTC noise prefix for one year, then restore missingness."""
    check(mask.shape == (len(t), 14) and mask.dtype.kind == "b" and len(t) > 0 and t[0] >= 0,
          "bad station mask")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, int(year)])))
    raw = rng.standard_normal((int(t[-1]) + 1, 14))[t]
    return np.where(mask, raw, np.nan)


def fit_pseudo(raw):
    """Estimate noise-column filling and scaling on eligible training rows only."""
    check(raw.ndim == 2 and raw.shape[1] == 14 and len(raw) > 0 and not np.isinf(raw).any(),
          "bad pseudo training")
    count = np.isfinite(raw).sum(0)
    fill = np.array([np.median(x[np.isfinite(x)]) if n else 0.
                     for x, n in zip(raw.T, count)])
    dense = np.where(np.isfinite(raw), raw, fill)
    center = dense.mean(0)
    sd = dense.std(0)
    return dict(
        n=len(raw), count=count.tolist(), fill=fill.tolist(),
        center=center.tolist(), sd=sd.tolist(),
        locked=((sd < 1e-8) | (count == 0)).tolist(),
    )


def transform_pseudo(raw, params):
    """Apply training statistics without refitting on the prediction period."""
    dense = np.where(np.isfinite(raw), raw, params["fill"])
    z = (dense - params["center"]) / np.where(params["locked"], 1., params["sd"])
    z[:, np.asarray(params["locked"])] = 0.
    return z.clip(-8., 8.)


def view_x(x, view, noise=None):
    """Keep row order and width identical across the four input views."""
    validate_x(x)
    check(view in ("W", "M", "S", "N42"), "unknown arm")
    z = np.array(x, order="C", copy=True)
    if view == "W":
        z[:, M] = 0.
    if view in ("W", "M"):
        z[:, S] = 0.
    if view == "N42":
        check(noise is not None and noise.shape == (len(x), 14), "pseudo width")
        z[:, S] = noise
    else:
        check(noise is None, "noise in real view")
    validate_x(z)
    return z


def fit(x, year, t, lead):
    """Train on complete, eligible historical rows. Return the model and support."""
    validate_x(x)
    check(len(x) == len(lead), "training mismatch")
    stats = support(year, t, lead)
    if stats["status"] == "insufficient_events":
        raise Insufficient(json.dumps(stats))
    params = config()["parameters"]
    clf = HistGradientBoostingClassifier(**params)
    clf.fit(x, outcomes(lead))
    check(clf.n_iter_ == params["max_iter"] and np.array_equal(clf.classes_, np.arange(5))
          and not clf.do_early_stopping_, "incomplete training")
    return clf, stats


def audit_mass(probs):
    """Reject missing classes, non-finite values and invalid probability mass."""
    check(probs.ndim == 2 and probs.shape[1] == 5 and len(probs) > 0
          and np.isfinite(probs).all(), "non-finite probability")
    error = np.abs(probs.sum(1) - 1.)
    bad = np.flatnonzero((error > TOL) | (probs < 0).any(1) | (probs > 1.).any(1))
    if bad.size:
        raise Invalid(f"probability violation at row {bad[0]}")
    return float(error.max())


def predict(model, x):
    """Return five disjoint masses plus the overlapping hit probability H."""
    validate_x(x)
    check(np.array_equal(model.classes_, np.arange(5)), "wrong class order")
    p = model.predict_proba(x)
    audit_mass(p)
    out = dict(zip(MASS, p.T, strict=True))
    out["H"] = out["p0"] + out["E"]
    return out
