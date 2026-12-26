"""Learn the signed local reward of issuing now versus waiting up to two hours."""

from dataclasses import dataclass
from math import inf

import numpy as np

from .config import DEV, NAMES, START


def need(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Online:
    """One uninterrupted hourly grid, including ineligible hours.

    fit is the last year used to fit the underlying score and its transforms.
    R, E and H describe past crossing, lead 1–2 and lead 0–2 respectively.
    """

    year: int
    fit: int
    split: str
    valid: np.ndarray
    R: np.ndarray
    E: np.ndarray
    H: np.ndarray

    def __post_init__(self):
        n = len(self.valid)
        need(self.valid.shape == (n,) and self.valid.dtype.kind == "b" and n >= 3, "clock")
        need(
            (self.split == "forward" and 2013 <= self.year <= 2019 and self.fit == self.year - 1)
            or (self.split == "validation" and self.year + 1 in DEV and self.fit == self.year - 1)
            or (self.split == "evaluation" and self.year in DEV and self.fit == self.year - 2),
            "cutoff or scope",
        )
        for a in (self.R, self.E, self.H):
            need(
                a.shape == (n,)
                and a.dtype == np.dtype("float64")
                and np.isfinite(a).all()
                and (a >= -1e-10).all()
                and (a <= 1 + 1e-10).all(),
                "score domain",
            )
        need(
            (self.E <= self.H + 1e-10).all() and (self.R + self.H <= 1 + 1e-10).all(),
            "probabilities",
        )

    @property
    def t(self):
        return np.arange(START, START + len(self.valid))

    @property
    def U(self):
        return self.E + 0.25 * self.H - 0.50 * (1.0 - self.H)

    @property
    def open(self):
        return self.valid & (self.E > 0.0) & (self.U > 0.0)

    def features(self):
        """A difference requires the current and preceding hours to be eligible."""
        x = np.column_stack((self.R, self.E, self.H, self.U))
        d = np.zeros((len(x), 3))
        d[1:] = np.diff(x[:, (0, 1, 3)], axis=0)
        d[1:][~(self.valid[:-1] & self.valid[1:])] = 0.0
        return np.column_stack((x, d))


def event_keys(f, events):
    e = tuple(int(x) for x in events)
    need(
        all(24 <= t < len(f.valid) + 63 for t in e)
        and all(y - x >= 25 for x, y in zip(e, e[1:])),
        "annual event keys",
    )
    return set(e)


def outcome(events, t):
    """Return reward and matched event. A negative issue time means no action."""
    if t < 0:
        return 0.0, -1
    for lead in (0, 1, 2):
        if t + lead in events:
            return (0.25 if not lead else 1.25), t + lead
    return -0.50, -1


def labels(f, events):
    """Construct offline training rows on the free reference trajectory.

    The forced wait sees only the first opportunity within the next two hours.
    It cannot change the reference trajectory. Future actions and rewards stay
    in the offline audit array, separate from the features at issue time.
    """
    need(f.split == "forward", "training requires forward forecasts")
    ev = event_keys(f, events)
    a = f.open
    last = -3
    chosen = []
    n = len(a) + 63
    cooled = 0
    for idx in np.flatnonzero(a):
        i = int(idx)
        t = i + START
        if t - last < 3:
            cooled += 1
            continue
        last = t
        # A deferred issue at t+2 needs complete follow-up through t+4.
        if t + 4 >= n:
            continue
        s = next((t + h for h in (1, 2) if a[i + h]), -1)
        now, e = outcome(ev, t)
        wait, ew = outcome(ev, s)
        chosen.append((t, s, e, ew, now, wait, now - wait))

    z = np.asarray(chosen, dtype=np.float64).reshape(-1, 7)
    t, s, e, ew, now, wait, y = z.T
    stat = dict(
        b=f.year,
        fit_through=f.fit,
        n_clock=len(a),
        eligible=int(f.valid.sum()),
        n_events=len(ev),
        reference_raw=int(a.sum()),
        cooling_excluded=cooled,
        incomplete_excluded=int(a.sum()) - cooled - len(y),
        rows=len(y),
        distinct_now_hits=len(set(e[e >= 0])),
        distinct_now_false=len(set(t[now < 0])),
        distinct_wait_hits=len(set(ew[ew >= 0])),
        first_1=int((s == t + 1).sum()),
        first_2=int((s == t + 2).sum()),
        no_trigger=int((s < 0).sum()),
        false_blocks_hit=int(((now < 0) & (wait > 0)).sum()),
        false_blocks_early=int(((now < 0) & (wait == 1.25)).sum()),
        positive=int((y > 0).sum()),
        zero=int((y == 0).sum()),
        negative=int((y < 0).sum()),
    )
    return dict(stat=stat, offline=z, x=f.features()[t.astype(int) - START], y=y.copy())


def fit(year, blocks):
    """Fit one standardized ridge model using consecutive years through year−2."""
    need(
        year in DEV and [b["stat"]["b"] for b in blocks] == list(range(2013, year - 1)),
        "missing, repeated or non-forward years",
    )
    for block in blocks:
        st = block["stat"]
        need(
            st["fit_through"] == st["b"] - 1
            and block["x"].shape == (st["rows"], len(NAMES))
            and block["y"].shape == (st["rows"],),
            "training provenance",
        )

    x = np.vstack([b["x"] for b in blocks])
    y = np.concatenate([b["y"] for b in blocks])
    need(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite target or features")
    support = {
        k: sum(b["stat"][k] for b in blocks)
        for k in (
            "rows", "distinct_now_hits", "distinct_now_false",
            "positive", "negative", "zero", "false_blocks_hit",
        )
    }
    need(
        len(y) >= 10
        and support["distinct_now_hits"] >= 3
        and support["distinct_now_false"] >= 3
        and np.ptp(y) > 0,
        "insufficient_support",
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mean = x.mean(axis=0)
        sd = x.std(axis=0, ddof=0)
        sd[sd < 1e-8] = 0.0
        z = (x - mean) / np.where(sd > 0, sd, 1.0)
        z[:, sd == 0] = 0.0
        z = np.column_stack((np.ones(len(z)), z))
        # Penalize slopes only. The first column holds the intercept.
        lhs = z.T @ z + np.diag([0.0] + [10.0] * len(NAMES))
        rhs = z.T @ y
        beta = np.linalg.solve(lhs, rhs)
        residual = float(np.max(np.abs(lhs @ beta - rhs))) / len(y)
        need(
            np.isfinite(np.r_[mean, sd, beta]).all() and residual <= 1e-10,
            "ridge numeric failure",
        )
    return dict(
        fold=year,
        fit_through=year - 2,
        feature_names=list(NAMES),
        support=support,
        mean=mean.tolist(),
        sd=sd.tolist(),
        beta=beta.tolist(),
        residual=residual,
    )


def predict(model, f):
    """Predict signed rewards, also setting standardized changes to zero."""
    need(
        f.split in ("validation", "evaluation")
        and f.fit == model["fit_through"]
        and model["fold"] == f.fit + 2
        and model["feature_names"] == list(NAMES),
        "application fold",
    )
    mu, sd, w = (np.asarray(model[k], float) for k in ("mean", "sd", "beta"))
    z = (f.features() - mu) / np.where(sd > 0, sd, 1.0)
    z[:, sd == 0] = 0.0
    terms = z * w[1:]
    net = w[0] + terms.sum(axis=1)
    ablation = w[0] + terms[:, :4].sum(axis=1)
    need(np.isfinite(net).all() and np.isfinite(ablation).all(), "invalid net prediction")
    return np.clip(net, -1.75, 1.75), np.clip(ablation, -1.75, 1.75)


def gates(f, model, c, j):
    """Keep all raw baseline triggers and add supplements before a single cooldown."""
    need(f.split != "forward" and c > 0 and (np.isfinite(c) or c == inf), "threshold")
    need(j.dtype.kind == "b" and j.shape == f.valid.shape and not (j & ~f.valid).any(), "invalid J")
    net, abl = predict(model, f)
    opportunity = f.open & ~j & (f.E >= c)
    actions = {
        "J": j,
        "fixed": j | opportunity,
        "net": j | (opportunity & (net > 0)),
        "mean_change": j | (opportunity & (abl > 0)),
    }
    return actions, net, abl, opportunity
