"""Small invented clocks for policy unit tests. No observed data or external readers."""
from __future__ import annotations

import numpy as np

from conditional_alert.development import History, assess_year
from conditional_alert.policy import Clock, Forecast, Source, START, digest, forward_labels


def mask(n, times=()):
    hours = np.arange(START, n-2)
    return np.isin(hours, tuple(times))


def forecast(year=2013, split="forward", n=260, scores=None, ineligible=(),
             visible=None, positive=(), risk=None):
    k = Clock(year, n, ~mask(n, ineligible), synthetic=True)
    cutoff = year-2 if split == "evaluation" else year-1
    s = Source(year, split, cutoff, digest(["synthetic", year, cutoff]),
               digest(["train", cutoff]), digest(["model", cutoff]), digest("config"))
    a = np.zeros((k.size, 7))
    for t, val in (scores or {}).items():
        a[t-START, 2] = val
    a[mask(n, positive), 2] = .75
    for t, val in (risk or {}).items():
        a[t-START, 0] = val
    a[:, -1] = 1.-a.sum(axis=1)
    if visible is None:
        visible = np.zeros((k.size, 4))
    return Forecast(k, s, a, visible)


def history(f, events, a=(), j=(), gate=(), legacy_a=None, legacy_j=None, missing=False):
    n = f.clock.n
    y = f.clock.year+(f.source.split == "validation")
    return History(y, f.source.split, f.clock, tuple(events), mask(n, gate), digest(["HIST", y]),
                   mask(n, a), None if missing else mask(n, j),
                   mask(n, a if legacy_a is None else legacy_a),
                   None if missing else mask(n, j if legacy_j is None else legacy_j),
                   "synthetic_missing" if missing else "")


def quiet_exclusions(events):
    # A crossing at e first becomes visible at e+2, and leaves the window at e+26.
    return [t for e in events for t in range(e+2, e+26)]


def supported(b=2013):
    n = 260
    visible = np.zeros((n-63, 4))
    visible[:, 0] = -20.
    visible[:, 1] = np.arange(n-63) % 4
    visible[:, 2] = 1e-10*np.arange(n-63)/(n-63)
    f = forecast(b, n=n, positive=[69, 99, 130, 160, 190, 220], visible=visible,
                 ineligible=quiet_exclusions((70, 100, 130)))
    return forward_labels(f, [70, 100, 130])


def inputs(y, *, no_support=False, missing_j=False):
    blocks = [forward_labels(forecast(b), []) if no_support else supported(b)
              for b in range(2013, y-1)]
    val = forecast(y-1, "validation", scores={68: .50}, ineligible=quiet_exclusions([70]))
    test = forecast(y, "evaluation", positive=[61, 98, 156], risk={128: .75},
                    ineligible=quiet_exclusions((65, 100, 130, 160, 200)))
    vh = history(val, [70], a=[68], j=[68], missing=missing_j)
    th = history(test, [65, 100, 130, 160, 200], a=[63, 128], j=[63, 128, 158],
                 gate=[61], legacy_a=[64], legacy_j=[64, 129])
    return blocks, val, test, vh, th


def synthetic_year(y, **kwargs):
    return assess_year(y, *inputs(y, **kwargs))
