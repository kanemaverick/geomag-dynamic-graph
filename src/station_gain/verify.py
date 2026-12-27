"""Evaluate all at-risk hours including those outside event windows."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from models import segment
from check import check
from timing import timing

RULES = {'cool3': 10, 'merge24': 5}


def replay(events, triggers, rule, lag=0):
    groups = []
    for t in triggers:
        if rule == 'cool3':
            if not groups or t >= groups[-1][0]+3:
                groups.append([t])
        elif not groups or t > groups[-1][-1]+24:
            groups.append([t])
        else:
            groups[-1].append(t)
    waiting = set(events)
    hits, false = {}, []
    for group in groups:
        for t in group:
            event = next((t+h+lag for h in (1, 2, 3) if t+h+lag in waiting), None)
            if event is not None:
                hits[event] = event-t-1-lag
                waiting.remove(event)
                break
        else:
            false.append(group[0])
    return hits, false


def counts(events, hits, false):
    return (len(events), len(hits), len(false), sum(v >= 1 for v in hits.values()),
            sum(v == 2 for v in hits.values()))


def lock(a, scores):
    rows = []
    for name, vec in scores.items():
        assert len(vec) == len(a['ix']) and np.isfinite(vec).all()
        grid = np.unique(vec)[::-1][:104]
        for rule, budget in RULES.items():
            choices = []
            for cut in np.r_[np.nextafter(grid[0], np.inf), grid]:
                t = a['ix'][vec >= cut]
                if len(t) > 104:
                    break
                n, h, f, e, two = counts(a['events'], *replay(a['events'], t, rule))
                if f <= budget:
                    choices.append(((e, h, -f, -len(t), cut), two))
            (e, h, nf, nr, threshold), two = max(choices)
            mask = vec >= threshold
            assert check(a['dst'], a['ix'], mask, 0, len(a['dst']), rule == 'cool3') == (
                n, h, -nf, e, two)
            rows.append(dict(model=name, rule=rule, threshold=threshold, n=n, raw=-nr,
                             early=e, two=two, hits=h, false=-nf))
    return pd.DataFrame(rows)


def score(a, mask, rule, lag):
    t = a['ix'][mask]
    hits, false = replay(a['events'], t, rule, lag)
    expected = counts(a['events'], hits, false)
    d = a['dst']
    if not lag:
        assert expected == check(d, a['ix'], mask, 0, len(d), rule == 'cool3')
    assert expected == timing(d, a['ix'], mask, 0, len(d), lag, rule == 'cool3')
    return hits, false


if __name__ == '__main__':
    qc, dest = map(Path, sys.argv[1:])
    a = segment(qc, 2022, 2023)
    with np.load(dest/'val.npz') as raw:
        table = lock(a, raw)
    with (dest/'thresholds.csv').open('x', newline='') as fp:
        table.to_csv(fp, index=False, lineterminator='\n')
    print(table.iloc[:6].to_string(index=False), len(table))
