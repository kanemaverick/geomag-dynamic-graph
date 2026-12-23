"""Fixed hourly experiment. The decision path never receives event labels."""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


HEAD, HORIZON = 59, 3
DST_LIMIT, HISTORY = -50., 24
N_RESAMPLES, SEED = 10_000, 20261223


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signals(features):
    """One split only, in chronological order. Preserve gaps and the original scale."""
    rho, residual_rho, amplitude = features.T
    return dict(jump=np.diff(rho, prepend=np.nan),
                density=rho,
                residual_jump=np.diff(residual_rho, prepend=np.nan),
                amplitude=amplitude)


def ready(dst):
    """All 24 fully observed hours [i-23,i] must be strictly above the limit."""
    ok = np.isfinite(dst) & (dst > DST_LIMIT)
    counts = np.convolve(ok, np.ones(HISTORY, dtype=int), mode="full")[:len(dst)]
    return counts == HISTORY


def eligible(dst, head=HEAD):
    mask = ready(dst)
    mask[:head] = False
    mask[-HORIZON:] = False
    return mask


def crossings(dst):
    """Onsets on the complete grid. Anchor the quiet history at event-1."""
    onset = np.isfinite(dst) & (dst <= DST_LIMIT)
    return np.flatnonzero(onset[1:] & ready(dst)[:-1]) + 1


def freeze(train_signals, train_mask):
    require(train_mask.any(), "empty fitting set")
    thresholds = {}
    for key, x in train_signals.items():
        chosen = x[train_mask]
        require(np.isfinite(chosen).all(), f"missing training signal {key}")
        thresholds[key] = float(np.quantile(chosen, 0.99, method="linear"))
    return thresholds


def issue(x, mask, threshold):
    """Suppressed triggers do not extend cooldown. Index distance is calendar time."""
    require(np.isfinite(x[mask]).all(), "missing eligible signal")
    triggers = np.flatnonzero(mask & (x >= threshold))
    alerts = []
    for i in triggers:
        if not alerts or i >= alerts[-1] + HORIZON:
            alerts.append(int(i))
    return len(triggers), alerts


def score(alerts, events):
    """Evaluate issued alerts afterwards. Missing denominators give blank CSV fields."""
    unused = set(events)
    hits = {}
    for i in alerts:
        for event in range(i + 1, i + HORIZON + 1):
            if event in unused:
                hits[i] = event
                unused.remove(event)
                break
    n, a, h = len(events), len(alerts), len(hits)
    leads = [e - i for i, e in hits.items()]
    counts = {f"lead_end_{k}h": leads.count(k) for k in (1, 2, 3)}
    mean = sum(leads) / h if h else None
    summary = dict(n_events=n, n_alerts=a, hits=h, misses=n-h, false_alarms=a-h,
                   pod=h/n if n else None, far=(a-h)/a if a else None,
                   csi=h/(n+a-h) if n+a-h else None, **counts,
                   positive_start_lead_hits=h-counts["lead_end_1h"],
                   mean_lead_end_h=mean, mean_lead_start_h=mean-1 if h else None)
    return hits, summary


def peak(jump, e):
    """Descriptive, using all three changes regardless of alarm eligibility."""
    require(3 <= e < len(jump), "incomplete pre-event window")
    values = jump[e-3:e]
    require(np.isfinite(values).all(), "missing pre-event change")
    i = int(np.argmax(values))  # earliest time wins ties, retain negative maxima
    return dict(j_m3=values[0], j_m2=values[1], j_m1=values[2],
                peak=values[i], peak_lag_h=i-3)


def paired_ci(differences):
    """Rows are events. Resample both paired contrasts jointly, 250 replicates at a time."""
    n, k = differences.shape
    require(n > 0 and np.isfinite(differences).all(), "invalid paired differences")
    rng = np.random.Generator(np.random.PCG64(SEED))
    means = np.empty((N_RESAMPLES, k))
    for start in range(0, N_RESAMPLES, 250):
        block = means[start:start+250]
        sample = rng.integers(n, size=(len(block), n), dtype=np.int64)
        block[:] = differences[sample].mean(axis=1)
    return np.quantile(means, [0.025, 0.975], axis=0, method="linear")
