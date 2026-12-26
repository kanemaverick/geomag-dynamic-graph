"""Year-balanced ridge logistic ranking with two fixed risk aggregations."""
from dataclasses import dataclass

import numpy as np


SETTINGS = dict(temperature=4.0, ridge=0.01, gradient_tolerance=1e-8,
                max_steps=60, max_halvings=30, armijo=1e-4, chunk=1024)
ARMS = ("robust", "mean", "W", "M", "N42")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def targets(t, events):
    """Integer annual event key for one or two hours' lead, or -1."""
    t, events = np.asarray(t), np.asarray(events)
    require(t.ndim == events.ndim == 1 and t.dtype.kind in "iu", "bad hour vector")
    require((np.diff(t.astype(np.int64)) > 0).all(), "unordered hours")
    require(not len(events) or (events.dtype.kind in "iu" and (events >= 0).all()
            and (np.diff(events.astype(np.int64)) > 0).all()), "unordered events")
    h = t.astype(np.int64)
    e = np.append(events.astype(np.int64), 100_000_000)
    first = e[np.searchsorted(e, h + 1)]
    return np.where(first <= h + 2, first, -1)


def balanced_weights(ids):
    """Split half the mass equally over events, the other half over negative hours."""
    ids = np.asarray(ids)
    require(ids.ndim == 1 and ids.dtype.kind == "i" and (ids >= -1).all(), "bad event ids")
    positive = ids >= 0
    n_negative = int((~positive).sum())
    if not positive.any() or not n_negative:
        raise ValueError("single_class_year")
    keys, group, counts = np.unique(ids[positive], return_inverse=True, return_counts=True)
    require(counts.max() <= 2, "more than two lead hours for an event")
    w = np.full(len(ids), 0.5 / n_negative, dtype=np.float64)
    w[positive] = 0.5 / (len(keys) * counts[group])
    event_mass = np.bincount(group, weights=w[positive])
    require(abs(w.sum()-1.) <= 1e-12 and abs(w[positive].sum()-0.5) <= 1e-12
            and np.max(np.abs(event_mass-0.5/len(keys))) <= 1e-12, "invalid weight sum")
    return w


@dataclass(frozen=True)
class Year:
    year: int
    x: np.ndarray
    ids: np.ndarray
    weights: np.ndarray


def make_year(year, x, ids):
    x = np.asarray(x, dtype=np.float64, order="C")
    ids = np.asarray(ids)
    require(x.ndim == 2 and x.shape[0] == len(ids) and x.shape[1] > 0
            and np.isfinite(x).all(), "bad year matrix")
    return Year(int(year), x, ids, balanced_weights(ids))


def aggregate(losses, mode):
    """Return unpenalized risk and its derivatives with respect to the annual losses."""
    losses = np.asarray(losses, dtype=np.float64)
    require(losses.ndim == 1 and len(losses) and np.isfinite(losses).all(), "bad losses")
    require(mode in ("mean", "robust"), "unknown aggregation")
    if mode == "mean":
        return float(losses.mean()), np.full(len(losses), 1.0 / len(losses))
    top = float(losses.max())
    temperature = SETTINGS["temperature"]
    scaled = np.exp(temperature * (losses - top))
    return float(top + np.log(scaled.mean()) / temperature), scaled / scaled.sum()


def _one_year(block, beta, derivatives):
    loss = 0.0
    p = len(beta)
    grad = np.zeros(p)
    hess = np.zeros((p, p))
    chunk = SETTINGS["chunk"]
    for start in range(0, len(block.ids), chunk):
        cut = slice(start, start + chunk)
        x, w = block.x[cut], block.weights[cut]
        sign = np.where(block.ids[cut] >= 0, 1.0, -1.0)
        margin = sign * (x @ beta[1:] + beta[0])
        loss += float(w @ np.logaddexp(0.0, -margin))
        if derivatives:
            q = np.exp(-np.logaddexp(0.0, margin))
            first = -w * sign * q
            second = w * q * (1.0 - q)
            grad[0] += first.sum()
            grad[1:] += x.T @ first
            hess[0, 0] += second.sum()
            hess[0, 1:] += x.T @ second
            hess[1:, 1:] += x.T @ (x * second[:, None])
    hess[1:, 0] = hess[0, 1:]
    return loss, grad, hess


def objective(years, beta, mode, derivatives=True):
    """Risk plus a single penalty outside the aggregation, never on the intercept."""
    require(len(years) > 0, "missing_year")
    require(all(y.year == years[0].year+i for i, y in enumerate(years)), "missing_year")
    beta = np.asarray(beta, dtype=np.float64)
    require(beta.ndim == 1 and np.isfinite(beta).all() and
            all(y.x.shape[1]+1 == len(beta) for y in years), "coefficient shape")
    annual = [_one_year(y, beta, derivatives) for y in years]
    losses = np.array([a[0] for a in annual])
    risk, alpha = aggregate(losses, mode)
    lam = SETTINGS["ridge"]
    total = risk + 0.5 * lam * float(beta[1:] @ beta[1:])
    require(np.isfinite(total), "nonfinite objective")
    if not derivatives:
        return total
    grads = np.stack([a[1] for a in annual])
    grad = alpha @ grads
    hess = sum(w*a[2] for w, a in zip(alpha, annual))
    if mode == "robust":
        centered = grads - grad
        hess += SETTINGS["temperature"] * (centered.T @ (centered * alpha[:, None]))
    grad[1:] += lam * beta[1:]
    hess[1:, 1:] += lam * np.eye(len(beta)-1)
    require(np.isfinite(grad).all() and np.isfinite(hess).all(), "nonfinite derivative")
    return total, grad, hess, losses, alpha


def fit(years, mode):
    """Deterministic damped Newton fit with a zero start and Armijo backtracking."""
    require(len(years) > 0, "missing_year")
    beta = np.zeros(years[0].x.shape[1]+1)
    for step in range(SETTINGS["max_steps"]+1):
        loss, grad, hess, losses, alpha = objective(years, beta, mode)
        error = float(np.abs(grad).max())
        if error <= SETTINGS["gradient_tolerance"]:
            return beta, dict(steps=step, objective=loss, max_abs_gradient=error,
                              penalty=0.5*SETTINGS["ridge"]*float(beta[1:] @ beta[1:]),
                              year_losses=losses.tolist(), year_weights=alpha.tolist())
        if step == SETTINGS["max_steps"]:
            break
        delta = np.linalg.solve(hess, grad)
        slope = float(grad @ delta)
        require(np.isfinite(slope) and slope > 0, "invalid Newton direction")
        for h in range(SETTINGS["max_halvings"]+1):
            scale = 2.0**(-h)
            proposal = beta - scale * delta
            if objective(years, proposal, mode, False) <= loss - SETTINGS["armijo"] * scale * slope:
                beta = proposal
                break
        else:
            raise ValueError("line_search_failed")
    raise ValueError("not_converged")


def ranking(logits):
    """Strictly increasing positive mapping; equal binary64 scores stay tied."""
    logits = np.asarray(logits, dtype=np.float64)
    require(logits.ndim == 1 and np.isfinite(logits).all(), "invalid logits")
    score = 0.5 + np.arctan(logits) / np.pi
    require(((score > 0) & (score < 1)).all(), "ranking_saturation")
    return score


def predict(x, beta):
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1]+1 == len(beta), "prediction width")
    # Row-wise reduction keeps the same arithmetic for full years and cut prefixes.
    z = np.einsum("ij,j->i", x, beta[1:], optimize=False) + beta[0]
    return z, ranking(z)


def tie_audit(logits, scores):
    logits, scores = np.asarray(logits), np.asarray(scores)
    require(np.array_equal(scores, ranking(logits)), "ranking mapping changed")
    order = np.argsort(logits, kind="stable")
    require((np.diff(scores[order]) >= 0).all(), "nonmonotone mapping")
    unique_logits = len(np.unique(logits))
    unique_scores = len(np.unique(scores))
    return dict(n=len(scores), distinct_logits=unique_logits, distinct_scores=unique_scores,
                equal_score_excess=len(scores)-unique_scores, collapsed=unique_logits-unique_scores,
                endpoints=int(((scores <= 0.) | (scores >= 1.)).sum()))
