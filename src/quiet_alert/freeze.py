"""Freeze the alert policy with validation data only."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from signals import predict, split
from train_folds import YEARS
from cursor import audit
from verify import lock, replay, score

NAMES = ['base', 'retune', 'joint', 'low', 'polar']
RULES = ['cool3', 'merge24']


def context(a, lag=0):
    eligible = set(a['ix'][a['g']])
    events = set(a['events'])
    target = {e for e in events if e-2-lag in eligible or e-3-lag in eligible}
    fixed = {e for e in events if e-2 in eligible}
    window = {e-h-lag for e in events for h in (1, 2, 3)}
    return eligible, target, fixed, window


def evaluate(a, mask, rule, ctx, lag=0, verify=False):
    eligible, target, fixed, window = ctx
    tt = a['ix'][mask]
    leads, first = replay(a['events'], tt, rule, lag)
    if verify:
        assert (leads, first) == score(a, mask, rule, lag)
        matched, fa = audit(a['events'], tt+lag, rule)
        assert {e: e-t-1 for e, t in matched.items()} == leads
        assert [t-lag for t in fa] == first
    early = {e for e, h in leads.items() if h >= 1}
    qualified = {e for e in early if e-leads[e]-1-lag in eligible}
    assert qualified <= target
    f_in = set(first) & eligible
    bad = set(tt)-window
    counts = dict(n=len(a['events']), hours=len(a['ix']), g_hours=len(eligible),
                  opportunities=len(target), g_early=len(qualified),
                  g_two=sum(leads[e] == 2 for e in qualified),
                  fixed=len(fixed), fixed_early=len(fixed & early),
                  early=len(early), two=sum(h == 2 for h in leads.values()),
                  hits=len(leads), missed=len(a['events'])-len(leads),
                  raw=len(tt), raw_bad=len(bad), false=len(first),
                  g_false=len(f_in), other_false=len(first)-len(f_in))
    return counts, leads, qualified, set(first), bad


def within(c, b):
    return (all(c[k] <= b[k] for k in ('false', 'g_false', 'other_false', 'raw_bad'))
            and c['early'] >= b['early'] and c['hits'] >= b['hits'])


def decision(a, scores, name, baseline, row):
    keep = scores['base'] >= baseline
    if row.fallback or name == 'base':
        return keep
    return np.where(a['g'], scores[name] >= row.threshold, keep)


def calibrate(year, a, scores):
    ctx = context(a)
    cuts = lock(a, {'base': scores['base']}).set_index('rule')
    rows = []
    for rule in RULES:
        base_cut = cuts.loc[rule, 'threshold']
        base = scores['base'] >= base_cut
        b = evaluate(a, base, rule, ctx, verify=True)[0]
        rows.append(dict(year=year, rule=rule, model='base', threshold=base_cut,
                         fallback=False, **b))
        outside = base & ~a['g']
        cap = 104-int(outside.sum())
        for name in NAMES[1:]:
            risk = scores[name]
            ranked = np.unique(risk[a['g']])[::-1]
            best = None
            for cut in np.r_[np.nextafter(ranked[0], np.inf), ranked[:cap]]:
                mask = outside | (a['g'] & (risk >= cut))
                if mask.sum() > 104:
                    break
                c = evaluate(a, mask, rule, ctx)[0]
                if not within(c, b):
                    continue
                rank = (c['g_early'], c['early'], c['hits'], -c['false'], -c['raw'], cut)
                if best is None or rank > best[0]:
                    best = (rank, cut, c)
            fallback = best is None
            _, cut, c = best if not fallback else (None, base_cut, b)
            rows.append(dict(year=year, rule=rule, model=name, threshold=cut,
                             fallback=fallback, **c))
    return rows


def freeze(work):
    with np.load(work/'historic.npz') as raw:
        data = dict(raw)
    rows = []
    for year in YEARS:
        val = split(data, year-1, year)
        fitted = joblib.load(work/f'model{year}.joblib')
        s = predict(val, fitted)
        rows.extend(calibrate(year, val, s))
    table = pd.DataFrame(rows)
    with (work/'frozen.csv').open('x', newline='') as fp:
        table.to_csv(fp, index=False, lineterminator='\n')
    print(table.tail(10).to_string(index=False))


if __name__ == '__main__':
    freeze(Path(sys.argv[1]))
