"""An exogenous logistic action head with a three-hour issue interval."""

from dataclasses import dataclass

import numpy as np


START = 61
NAMES = ("R", "p0", "E", "p2", "F", "dR", "dp0", "dE")
ARMS = ("aware", "myopic", "E11")
SETTINGS = dict(
    early_weight=8.0, reward_weight=2.0, ridge=0.02,
    sd_floor=0.01, constant_below=1e-10, clip=8.0,
    initial_intercept=-3.0, initial_slopes=0.0, gradient_tol=1e-7,
    max_steps=160, max_backtracks=32, armijo=1e-4, contraction=0.5,
    curvature_tol=1e-12, early_reward=1.25, now_reward=0.25, false_reward=-0.5,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


class FitFailure(RuntimeError):
    """No fitted head is returned for a failed optimization."""

    def __init__(self, reason, trace=None):
        super().__init__(reason)
        self.trace = [] if trace is None else trace


@dataclass(frozen=True)
class Clock:
    """One year of uninterrupted issue hours. No outcome or decision input."""

    year: int
    fit_through: int
    split: str
    valid: np.ndarray
    scores: np.ndarray

    def __post_init__(self):
        n = len(self.valid)
        require(n >= 3 and self.valid.shape == (n,) and self.valid.dtype.kind == "b", "grid")
        require(self.split in ("forward", "validation", "evaluation"), "split")
        require(self.fit_through == self.year - (2 if self.split == "evaluation" else 1),
                "base cutoff")
        z = self.scores
        require(z.shape == (n, 5) and z.dtype == np.dtype("float64")
                and np.isfinite(z).all(), "scores")
        require((z >= -1e-10).all() and (z <= 1 + 1e-10).all()
                and (z[:, 3] <= z[:, 2] + 1e-10).all()
                and (z[:, [0, 1, 2, 4]].sum(axis=1) <= 1 + 1e-10).all(), "score domain")

    @property
    def t(self):
        return np.arange(START, START + len(self.valid), dtype=np.int32)

    @property
    def n_hours(self):
        return len(self.valid) + START + 2

    def features(self):
        # Never connect two observations across a missing or ineligible hour.
        change = np.zeros((len(self.valid), 3))
        change[1:] = np.diff(self.scores[:, :3], axis=0)
        change[1:][~(self.valid[:-1] & self.valid[1:])] = 0.0
        return np.column_stack((self.scores, change))


def event_set(clock, events):
    e = tuple(events)
    require(all(isinstance(t, (int, np.integer)) and 24 <= t < clock.n_hours for t in e)
            and all(b - a >= 25 for a, b in zip(e, e[1:])), "annual event keys")
    return set(map(int, e))


@dataclass(frozen=True)
class Sample:
    year: int
    fit_through: int
    x: np.ndarray
    trainable: np.ndarray
    early: np.ndarray
    reward: np.ndarray
    support: dict


def forward_sample(clock, events):
    """Only offline labels use future events and the complete follow-up mask."""
    require(clock.split == "forward", "forward training only")
    event = event_set(clock, events)
    t = clock.t
    mask = clock.valid & (t + 4 < clock.n_hours)
    early = np.zeros(len(t), dtype=bool)
    now = np.zeros(len(t), dtype=bool)
    supported = set()
    for e in event:
        for h in (1, 2):
            i = e - h - START
            if 0 <= i < len(t) and mask[i]:
                early[i] = True
                supported.add(e)
        if 0 <= e - START < len(t) and mask[e - START]:
            now[e - START] = True
    reward = np.where(early, SETTINGS["early_reward"],
                      np.where(now, SETTINGS["now_reward"], SETTINGS["false_reward"]))
    reward[~mask] = 0.0
    support = dict(year=clock.year, fit_through=clock.fit_through, clock=len(t),
                   eligible=int(clock.valid.sum()), trainable=int(mask.sum()),
                   events=len(event), distinct_early=len(supported), positive=int(early.sum()),
                   negative=int((mask & ~early).sum()), same_hour=int(now.sum()),
                   sparse=len(supported) < 10)
    return Sample(clock.year, clock.fit_through, clock.features(), mask, early, reward, support)


def expectation(p, reward, aware=True):
    """Return the expected reward, its gradient w.r.t. p, and issue marginals.

    Call separately per year. Each p is conditional on being free and cannot
    otherwise depend on past draws. Zero-probability hours still advance time.
    """
    p = np.asarray(p, dtype=float)
    r = np.asarray(reward, dtype=float)
    require(p.ndim == 1 and p.shape == r.shape and np.isfinite(r).all()
            and ((p >= 0.0) & (p <= 1.0)).all(), "action probabilities or rewards")
    if not aware:
        return float(p @ r), r.copy(), p.copy()
    probs = p.tolist()
    free = [0.0] * len(p)
    issued = [0.0] * len(p)
    one = two = 0.0
    for i, chance in enumerate(probs):
        free[i] = 1.0 - (one + two)
        issued[i] = chance * free[i]
        two, one = one, issued[i]
    # Total derivative through the next two mutually exclusive issue times.
    grad = r.tolist()
    one = two = 0.0
    for i in range(len(probs) - 1, -1, -1):
        adjoint = grad[i] - (one + two)
        grad[i] = free[i] * adjoint
        two, one = one, probs[i] * adjoint
    a = np.asarray(issued)
    require(((a >= -1e-12) & (a <= 1 + 1e-12)).all(), "marginal domain")
    return float(a @ r), np.asarray(grad), a


@dataclass(frozen=True)
class Training:
    year: int
    transform: dict
    blocks: tuple
    hours: int
    support: tuple


def design(features, transform):
    mean, sd = (np.asarray(transform[k], dtype=float) for k in ("mean", "sd"))
    scale = np.maximum(SETTINGS["sd_floor"], sd)
    x = (features - mean) / scale
    x[:, sd < SETTINGS["constant_below"]] = 0.0
    c = SETTINGS["clip"]
    return np.column_stack((np.ones(len(x)), np.clip(x, -c, c)))


def prepare(year, samples):
    """One shared transform and one fixed trainable-hour denominator."""
    require(2015 <= year <= 2021 and
            [s.year for s in samples] == list(range(2013, year - 1)), "training years")
    for s in samples:
        require(s.fit_through == s.year - 1, "training cutoff")
        require(s.x.shape == (len(s.trainable), len(NAMES)) and np.isfinite(s.x).all()
                and s.early.shape == s.reward.shape == s.trainable.shape
                and s.trainable.dtype.kind == s.early.dtype.kind == "b"
                and np.isfinite(s.reward).all() and not np.any(s.early & ~s.trainable),
                "training inputs")
        if not (np.any(s.early) and np.any(s.trainable & ~s.early)):
            raise FitFailure("missing class in a training year")
    if sum(s.support["distinct_early"] for s in samples) < 3:
        raise FitFailure("fewer than three distinct early events")
    observed = np.vstack([s.x[s.trainable] for s in samples])
    transform = dict(mean=observed.mean(axis=0).tolist(), sd=observed.std(axis=0).tolist())
    hours = len(observed)
    del observed
    blocks = tuple((design(s.x, transform), s.trainable, s.early, s.reward) for s in samples)
    return Training(year, transform, blocks, hours, tuple(s.support for s in samples))


def objective(beta, data, arm):
    """Weighted binary cross-entropy minus expected reward plus slope penalty."""
    require(arm in ARMS[:2], "learning arm")
    require(beta.shape == (len(NAMES) + 1,) and np.isfinite(beta).all(), "coefficient domain")
    loss = 0.0
    ret = 0.0
    g = np.zeros_like(beta, dtype=float)
    for x, mask, early, reward in data.blocks:
        logit = x @ beta
        prob = np.exp(-np.logaddexp(0.0, -logit))
        p = np.where(mask, prob, 0.0)
        val, grad, _ = expectation(p, reward, aware=arm == "aware")
        w = np.where(early, SETTINGS["early_weight"], 1.0) * mask
        loss += float(w @ np.logaddexp(0.0, np.where(early, -logit, logit)))
        ret += val
        dz = w * (prob - early) - SETTINGS["reward_weight"] * grad * p * (1.0 - p)
        g += x.T @ dz
    penalty = SETTINGS["ridge"] * float(beta[1:] @ beta[1:]) / 2.0
    f = (loss - SETTINGS["reward_weight"] * ret) / data.hours + penalty
    g /= data.hours
    g[1:] += SETTINGS["ridge"] * beta[1:]
    if not np.isfinite(f) or not np.isfinite(g).all():
        raise FitFailure("nonfinite objective or derivative")
    return f, g, dict(supervised=loss / data.hours, expected=ret / data.hours, penalty=penalty)


def fit(data, arm):
    """Full-batch BFGS with deterministic Armijo search and a stationarity test."""
    cfg = SETTINGS
    beta = np.full(len(NAMES) + 1, cfg["initial_slopes"])
    beta[0] = cfg["initial_intercept"]
    eye = np.eye(len(beta))
    inverse = eye.copy()
    trace = []
    f, g, parts = objective(beta, data, arm)
    for i in range(cfg["max_steps"] + 1):
        norm = float(np.linalg.norm(g, np.inf))
        row = dict(step=i, loss=f, gradient_inf=norm, **parts)
        trace.append(row)
        if norm <= cfg["gradient_tol"]:
            return dict(year=data.year, fit_through=data.year - 2, arm=arm,
                        transform=data.transform, features=list(NAMES), beta=beta.tolist(),
                        steps=i, gradient_inf=norm, trainable=data.hours), trace
        if i == cfg["max_steps"]:
            break
        d = -(inverse @ g)
        if not np.isfinite(d).all():
            raise FitFailure("nonfinite search direction", trace)
        if float(d @ g) >= 0.0:
            inverse = eye.copy()
            d = -g
            row["restart"] = True
        slope = float(d @ g)
        for k in range(cfg["max_backtracks"] + 1):
            alpha = cfg["contraction"] ** k
            trial = beta + alpha * d
            value, grad, new_parts = objective(trial, data, arm)
            if value <= f + cfg["armijo"] * alpha * slope:
                break
        else:
            raise FitFailure("line search exhausted", trace)
        row["backtracks"] = k
        s, y = trial - beta, grad - g
        sy = float(s @ y)
        if sy > cfg["curvature_tol"] * np.linalg.norm(s) * np.linalg.norm(y):
            v = eye - np.outer(s, y) / sy
            inverse = v @ inverse @ v.T + np.outer(s, s) / sy
            inverse = (inverse + inverse.T) * 0.5
        else:
            inverse = eye.copy()
            row["restart"] = True
        beta, f, g, parts = trial, value, grad, new_parts
    raise FitFailure("gradient tolerance not reached", trace)


def ranking(logit):
    """Fixed positive monotone export map, separate from the training probability."""
    require(np.isfinite(logit).all(), "nonfinite logit")
    score = 0.5 + np.arctan(logit) / np.pi
    require(((score > 0) & (score < 1)).all(), "saturated ranking")
    return score


def predict(model, clock):
    require(clock.split in ("validation", "evaluation") and
            clock.fit_through == model["fit_through"] == model["year"] - 2 and
            model["features"] == list(NAMES) and model["arm"] in ARMS[:2], "application fold")
    logits = design(clock.features(), model["transform"]) @ np.asarray(model["beta"])
    return ranking(logits), logits
