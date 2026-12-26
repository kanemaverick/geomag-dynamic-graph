"""Event-balanced logistic heads on forward first-passage masses."""

from dataclasses import dataclass

import numpy as np

from conditional_alert.r04.cooldown.core import START, event_set, ranking, require
from conditional_alert.r04.joint_path import audit, early


ARMS = ("tail", "average", "joint")
ORDER = ("-1", "0", "1", "2", "none")
NAMES = ("sqrt_past", "sqrt_now", "sqrt_one", "sqrt_two")
SETTINGS = dict(temperature=2.0, ridge=0.05, sd_floor=0.01, initial=0.0,
                max_steps=100, gradient_tol=1e-8, max_backtracks=32, armijo=1e-4,
                min_events=10, sparse_year=10, min_negative_ess_warning=10)


class FitFailure(RuntimeError):
    def __init__(self, reason, trace=None):
        super().__init__(reason)
        self.trace = [] if trace is None else trace


@dataclass(frozen=True)
class MassClock:
    """A complete unfiltered year, with separate forward and application roles."""

    year: int
    fit_through: int
    split: str
    valid: np.ndarray
    mass: np.ndarray
    order: tuple = ORDER

    def __post_init__(self):
        require(self.order == ORDER and self.split in ("forward", "validation", "evaluation"),
                "class order or role")
        require(self.fit_through == self.year - (2 if self.split == "evaluation" else 1),
                "base cutoff")
        require(self.valid.shape == (len(self.mass),) and len(self.valid) >= 3
                and self.valid.dtype.kind == "b", "eligibility")
        audit(self.mass)

    @property
    def t(self):
        return np.arange(START, START + len(self.valid), dtype=np.int32)

    @property
    def n_hours(self):
        return len(self.valid) + START + 2

    def features(self):
        # The fifth mass is determined by the four first-passage probabilities.
        return np.sqrt(self.mass[:, :4])


@dataclass(frozen=True)
class Sample:
    year: int
    fit_through: int
    x: np.ndarray
    event_weight: np.ndarray
    support: dict


def forward_sample(clock, events):
    """Split each supported event's unit weight among its usable early hours."""
    require(clock.split == "forward", "forward training only")
    event = event_set(clock, events)
    usable = clock.valid & (clock.t + 4 < clock.n_hours)
    w = np.zeros(len(usable))
    count = 0
    for e in sorted(event):
        idx = [j for j in (e - START - 2, e - START - 1) if 0 <= j < len(w) and usable[j]]
        if idx:
            require(not np.any(w[idx]), "duplicate event membership")
            w[idx] = 1.0 / len(idx)
            count += 1
    pos = int((w > 0).sum())
    support = dict(year=clock.year, fit_through=clock.fit_through, clock=len(usable),
                   eligible=int(clock.valid.sum()), trainable=int(usable.sum()), events=len(event),
                   distinct_early=count, positive=pos, negative=int(usable.sum())-pos,
                   sparse=count < SETTINGS["sparse_year"])
    require(w.sum() == count, "event weights")
    return Sample(clock.year, clock.fit_through, clock.features()[usable], w[usable], support)


@dataclass(frozen=True)
class Training:
    year: int
    transform: dict
    positive: np.ndarray
    negative: np.ndarray
    pos_weights: np.ndarray
    support: tuple


def design(x, transform):
    sd = np.maximum(SETTINGS["sd_floor"], transform["sd"])
    return np.column_stack((np.ones(len(x)), (x - transform["mean"]) / sd))


def prepare(year, samples):
    """Pool trainable opportunities only. Both heads receive this same object."""
    require(2015 <= year <= 2021 and
            [s.year for s in samples] == list(range(2013, year - 1)), "training years")
    for s in samples:
        require(s.fit_through == s.year - 1 and s.x.shape == (len(s.event_weight), len(NAMES))
                and np.isfinite(s.x).all() and s.event_weight.shape == (len(s.x),)
                and np.isin(s.event_weight, [0.0, 0.5, 1.0]).all()
                and s.event_weight.sum() == s.support["distinct_early"], "training provenance")
        if not (np.any(s.event_weight > 0) and np.any(s.event_weight == 0)):
            raise FitFailure("missing class in a forward year")
    w = np.concatenate([s.event_weight for s in samples])
    if w.sum() < SETTINGS["min_events"]:
        raise FitFailure("insufficient event support")
    x = np.vstack([s.x for s in samples])
    transform = dict(mean=x.mean(axis=0).tolist(), sd=x.std(axis=0, ddof=0).tolist())
    z = design(x, transform)
    if np.linalg.matrix_rank(z) != len(NAMES) + 1:
        raise FitFailure("rank-deficient forward design")
    pos = w > 0
    return Training(year, transform, z[pos], z[~pos], w[pos] / w.sum(),
                    tuple(s.support for s in samples))


def negative_loss(logits, arm):
    """Negative loss before the outer class weight. Normalize after centering."""
    z = np.asarray(logits, dtype=np.float64)
    require(arm in ARMS[:2] and z.ndim == 1 and len(z) and np.isfinite(z).all(),
            "negative logit vector")
    loss = np.logaddexp(0.0, z)
    if arm == "average":
        return float(loss.mean()), np.full(len(z), 1.0 / len(z))
    peak = float(loss.max())
    temperature = SETTINGS["temperature"]
    with np.errstate(under="ignore", over="ignore"):
        exp = np.exp(temperature * (loss - peak))
    return peak + float(np.log(exp.mean())) / temperature, exp / exp.sum()


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def objective(beta, data, arm):
    """Value, exact gradient, Hessian and diagnostics, including tail concentration."""
    require(beta.shape == (len(NAMES) + 1,) and np.isfinite(beta).all(), "parameters")
    xp, xn, wp = data.positive, data.negative, data.pos_weights
    zp, zn = xp @ beta, xn @ beta
    lp = float(wp @ np.logaddexp(0.0, -zp))
    ln, wn = negative_loss(zn, arm)
    pp, pn = sigmoid(-zp), sigmoid(zn)
    gn = xn.T @ (wn * pn)
    g = 0.5 * (gn - xp.T @ (wp * pp))
    hp = xp.T @ (xp * (wp * pp * (1.0 - pp))[:, None])
    hn = xn.T @ (xn * (wn * pn * (1.0 - pn))[:, None])
    if arm == "tail":
        # Derivative of the softmax weights. Use a centered covariance.
        centered = xn * pn[:, None] - gn
        hn += SETTINGS["temperature"] * (centered.T @ (centered * wn[:, None]))
    h = (hp + hn) * 0.5
    strength = SETTINGS["ridge"]
    penalty = strength * float(beta[1:] @ beta[1:]) / 2.0
    g[1:] += strength * beta[1:]
    h[1:, 1:] += strength * np.eye(len(NAMES))
    value = 0.5 * (lp + ln) + penalty
    if not (np.isfinite(value) and np.isfinite(g).all() and np.isfinite(h).all()):
        raise FitFailure("nonfinite objective")
    details = dict(pos_loss=lp, neg_loss=ln, penalty=penalty, negative_count=len(xn),
                   neg_ess=float(1.0 / (wn @ wn)), max_neg_weight=float(wn.max()))
    return value, g, h, details


def fit(data, arm):
    """Single-start damped Newton with a fixed maximum number of halvings."""
    cfg = SETTINGS
    beta = np.full(len(NAMES) + 1, cfg["initial"])
    f, g, h, parts = objective(beta, data, arm)
    trace = []
    for step in range(cfg["max_steps"] + 1):
        norm = float(np.linalg.norm(g, np.inf))
        row = dict(step=step, loss=f, gradient_inf=norm, **parts)
        trace.append(row)
        try:
            lower = np.linalg.cholesky(h)
        except np.linalg.LinAlgError as exc:
            raise FitFailure("curvature", trace) from exc
        if norm <= cfg["gradient_tol"]:
            # This local curvature diagnostic is not used to select the model.
            h_loss = h.copy()
            h_loss[1:, 1:] -= cfg["ridge"] * np.eye(len(NAMES))
            edf = float(np.trace(np.linalg.solve(h, h_loss)))
            return dict(year=data.year, fit_through=data.year - 2, arm=arm,
                        transform=data.transform, features=list(NAMES), beta=beta.tolist(),
                        steps=step, gradient_inf=norm, curvature_df=edf,
                        neg_ess=parts["neg_ess"], max_neg_weight=parts["max_neg_weight"],
                        concentrated=parts["neg_ess"] < cfg["min_negative_ess_warning"]), trace
        if step == cfg["max_steps"]:
            break
        direction = np.linalg.solve(lower.T, np.linalg.solve(lower, -g))
        slope = float(g @ direction)
        if not np.isfinite(slope) or slope >= 0.0:
            raise FitFailure("invalid descent", trace)
        for k in range(cfg["max_backtracks"] + 1):
            alpha = 0.5 ** k
            trial = beta + alpha * direction
            new_f, new_g, new_h, new_parts = objective(trial, data, arm)
            if new_f <= f + cfg["armijo"] * alpha * slope:
                break
        else:
            raise FitFailure("line search exhausted", trace)
        row["backtracks"] = k
        beta, f, g, h, parts = trial, new_f, new_g, new_h, new_parts
    raise FitFailure("gradient tolerance not reached", trace)


def predict(model, clock):
    require(clock.split in ("validation", "evaluation") and model["arm"] in ARMS[:2]
            and model["features"] == list(NAMES)
            and model["year"] - 2 == model["fit_through"] == clock.fit_through, "application cutoff")
    z = design(clock.features(), model["transform"]) @ np.asarray(model["beta"])
    return ranking(z), z


def check_mass(mass, counts, saved_e):
    """Verify order by exact reconstruction from four-bit crossing counts."""
    from conditional_alert.r04.joint_path import probabilities

    audit(mass)
    original, _, _ = probabilities(counts)
    require(np.array_equal(original, mass), "mass or order mismatch")
    require(np.array_equal(early(mass), saved_e), "early score mismatch")
