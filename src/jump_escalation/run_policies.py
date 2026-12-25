"""Freeze and audit all policies without tuning on the replay years."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from fit_batch import (CLOCK, PREV, YEARS, backbones, data, predict, predict_all, save)
from decisions import grid, measure, raw_mask
from protected import protected
from evaluate_evolution import paired
from replay_clock import stamp


def annual(cache, clock, work, year, shift, old):
    df, a, x = data(clock, work, year-int(shift < 0), max(0, shift))
    legacy = predict(df, joblib.load(clock/f'fit{year}.joblib'))
    scores = predict_all(joblib.load(work/f'batch{year}.joblib'), x, legacy)
    masks = {r: backbones(cache, year, a, r, old)[:2] for r in ('cool3', 'merge24')}
    return df, a, scores, masks


def invalid(b, trial):
    c = trial[0]
    return bool(trial[2]-b[2] or c['hits'] < b[0]['hits'] or c['early'] < b[0]['early']
                or c['raw_bad'] > b[0]['raw_bad'] or c['raw'] > 104)


def evaluate(df, a, s, masks, rule, lag, locks=None):
    base, ref = masks[rule]
    baseline = measure(a, df, ref, s['old'], 'normal', rule, lag)
    for name, watch, mode, score in grid(rule):
        mask = raw_mask(df, base, ref, s[score], watch)
        trial = measure(a, df, mask, s[score], mode, rule, lag)
        fallback = invalid(baseline, trial) if locks is None else bool(locks.loc[name, 'fallback'])
        yield name, fallback, trial, baseline if fallback else trial, baseline


def lock(cache, clock, work, old):
    rows = []
    for year in YEARS:
        args = annual(cache, clock, work, year, -1, old)
        for rule in args[-1]:
            for name, fallback, trial, outcome, baseline in evaluate(*args, rule, 0):
                rows.append(dict(year=year, rule=rule, model=name, fallback=fallback,
                                 trial_added_false=len(trial[2]-baseline[2]),
                                 trial_early=trial[0]['early']-baseline[0]['early'],
                                 trial_upgrades=trial[0]['upgrades'], **outcome[0]))
    with (work/'locked.csv').open('x', newline='') as fp:
        pd.DataFrame(rows).to_csv(fp, index=False, lineterminator='\n')


def order(cache, clock, work, out, old):
    from hashlib import sha256
    locks = pd.read_csv(work/'locked.csv')
    print('Locked', sha256((work/'locked.csv').read_bytes()).hexdigest(), flush=True)
    refcuts = pd.read_csv(CLOCK/'tables'/'locked.csv', float_precision='round_trip')
    refcuts = refcuts[refcuts.model == 'short_only'].set_index(['year', 'rule'])
    check = pd.read_csv(CLOCK/'tables'/'protected.csv').set_index(['year', 'delay', 'rule', 'model'])
    table, events, alerts, diagnostic, risk = [], [], [], [], []
    for year in YEARS:
        for shift in (-1, 0, 1):
            df, a, s, masks = annual(cache, clock, work, year, shift, old)
            if shift == 0:
                for k, p in s.items():
                    r = df[['year', 'age', 'target']].copy()
                    r[['none', 'short', 'middle', 'far']] = p
                    r['model'] = k
                    risk.append(r)
            for rule, (base, ref) in masks.items():
                cuts = locks[(locks.year == year) & (locks.rule == rule)].set_index('model')
                for delay in (['station1'] if shift == 1 else ['on_time'] if shift < 0
                              else ['on_time', 'chain1']):
                    lag = int(delay == 'chain1')
                    results = list(evaluate(df, a, s, masks, rule, lag, cuts))
                    if shift < 0:
                        for name, fallback, trial, result, baseline in results:
                            assert fallback == invalid(baseline, trial)
                            assert all(cuts.loc[name, key] == val for key, val in result[0].items())
                        continue
                    baseline = results[0][-1]
                    previous = check.loc[year, delay, rule, 'short_only']
                    sixth_mask = protected('short_only', ref, base, df, s['old'], refcuts.loc[year, rule])
                    if previous.fallback:
                        sixth_mask = ref
                    sixth = measure(a, df, sixth_mask, s['old'], 'normal', rule, lag)
                    for tag, outcome in [('previous', baseline), ('short_only', sixth)]:
                        known = check.loc[year, delay, rule, tag]
                        assert all(outcome[0][k] == known[k] for k in
                                   ('n', 'early', 'two', 'hits', 'raw', 'raw_bad', 'false', 'g_false'))
                        results.append(('previous' if tag == 'previous' else 'sixth',
                                        False, outcome, outcome, baseline))
                    for name, fb, trial, outcome, b in results:
                        c, leads, fa, upgrades = outcome
                        before = b[1]
                        tags = dict(year=year, delay=delay, rule=rule, model=name)
                        table.append(dict(**tags, fallback=fb, **c, new_false=len(fa-b[2]),
                                          gone_false=len(b[2]-fa),
                                          gained=sum(h >= 1 and before.get(e, -1) < 1
                                                     for e, h in leads.items()),
                                          lost=sum(h >= 1 and leads.get(e, -1) < 1
                                                   for e, h in before.items())))
                        if delay != 'on_time':
                            continue
                        diagnostic.append(dict(year=year, rule=rule, model=name,
                                               fallback=fb, **trial[0]))
                        for e in sorted(a['events']):
                            if name == 'previous' or leads.get(e) != before.get(e):
                                events.append(dict(year=year, rule=rule, model=name,
                                                   crossing=stamp(a, e), prev_h=before.get(e, -1),
                                                   lead_h=leads.get(e, -1)))
                        for t in sorted(upgrades | (fa ^ b[2])):
                            alerts.append(dict(year=year, rule=rule, model=name, issue=stamp(a, t),
                                               upgrade=t in upgrades, prev_false=t in b[2], false=t in fa))
    out.mkdir(exist_ok=True, parents=True)
    for filename, records in [('warnings', table), ('events', events),
                              ('alarms', alerts), ('unrestricted', diagnostic)]:
        save(records, out/(filename+'.csv'))
    df = pd.DataFrame(table)
    # Round-five comparison helper internally names its second reference "base".
    pairs = pd.DataFrame(paired(df.replace({'model': {'sixth': 'base'}})))
    save(pairs.replace({'model': {'base': 'sixth'}, 'reference': {'base': 'sixth'}}), out/'paired.csv')
    save(pd.concat(risk, ignore_index=True), work/'scores.csv')
    for f in ('folds.csv', 'locked.csv'):
        (out/f).write_bytes((work/f).read_bytes())


if __name__ == '__main__':
    cache, clock, work, out = map(Path, sys.argv[1:])
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    lock(cache, clock, work, old)
    order(cache, clock, work, out, old)
