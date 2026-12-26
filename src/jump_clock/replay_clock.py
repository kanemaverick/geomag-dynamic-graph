"""Audit the entire warning stream and each change to its raw triggers."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from clock_data import PREV, YEARS, backbones, context, freeze, save
from fit_clock import (STRATEGIES, RULES, predict, decide, probability,
                       forecast_hours, conditional)
from interference import blocked
from evaluate_evolution import paired


def stamp(a, t):
    return str(a['time'][t].astype('datetime64[h]'))


def run_policy(df, a, scores, base, ref, rule, lag, cuts):
    view = context(a, df)
    ctx = freeze.context(view, lag)
    for name in ('previous', 'base', *STRATEGIES):
        mask = base if name == 'base' else ref
        watch = np.zeros(len(df), bool)
        if name in STRATEGIES:
            cut = cuts.loc[name]
            mask, watch = decide(ref, df.row.to_numpy(), probability(scores, name), name,
                                 cut.threshold, cut.fallback)
            assert np.array_equal(mask[~view['g']], ref[~view['g']])
        c, leads, qualified, fa, _ = freeze.evaluate(view, mask, rule, ctx, lag, verify=True)
        early = {e for e, h in leads.items() if h >= 1}
        triggers = a['ix'][mask]+lag
        denied = {}
        if rule == 'cool3':
            denied = blocked(a['events'], triggers)
            opportunities = {e for e in a['events'] if {e-2, e-3} & set(triggers)}
            assert set(denied) == opportunities-early
        if name == 'previous':
            reference, start, before, prior = leads, fa, early, denied
        # Audit trigger differences using the actual issue clock, including latency.
        held = set(a['ix'][ref & ~mask]+lag)
        added = set(a['ix'][~ref & mask]+lag)
        window = {e-h for e in a['events'] for h in (1, 2, 3)}
        timely = {e-h for e in a['events'] for h in (2, 3)}
        c.update(watch=int(watch.sum()), held=len(held), held_bad=len(held-window),
                 held_timely=len(held & timely), added=len(added), added_bad=len(added-window),
                 added_timely=len(added & timely), gained=len(early-before), lost=len(before-early),
                 new_false=len(fa-start), gone_false=len(start-fa), blocked=len(denied),
                 rescued=len(set(prior) & early), newly_blocked=len(set(denied) & before),
                 delayed=sum(leads[e] < reference[e] for e in leads.keys() & reference.keys()),
                 dropped=len(reference.keys()-leads.keys()), recovered=len(leads.keys()-reference.keys()))
        events, changes = [], []
        for e in sorted(a['events']):
            h = leads.get(e, -1)
            if name == 'previous' or h != reference.get(e, -1) or denied.get(e) != prior.get(e):
                events.append(dict(crossing=stamp(a, e), prev_h=reference.get(e, -1), lead_h=h,
                                   post=e in qualified, blocked=e in denied,
                                   suppressed=stamp(a, denied[e][0]+1) if e in denied else '',
                                   blocker=stamp(a, denied[e][1]+1) if e in denied else ''))
        for t in sorted(fa ^ start):
            changes.append(dict(issue=stamp(a, t+lag+1), added=t in fa, post=t in ctx[0]))
        edits = []
        if name in STRATEGIES:
            for t in sorted(held | added):
                e = next((e for e in a['events'] if t < e <= t+3), None)
                edits.append(dict(issue=stamp(a, t+1), action='hold' if t in held else 'add',
                                  crossing=stamp(a, e) if e is not None else '',
                                  possible_h=e-t-1 if e is not None else -1))
        yield name, c, events, changes, edits


def run(cache, work, out):
    out.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    check = pd.read_csv(PREV/'warnings.csv').set_index(['year', 'delay', 'rule', 'model'])
    table = pd.read_csv(work/'locked.csv', float_precision='round_trip')
    yearly, ledger, false, actions, risk = [], [], [], [], []
    for year in YEARS:
        fitted = joblib.load(work/f'fit{year}.joblib')
        for shift in (-1, 0, 1):
            val = shift == -1
            df, a = joblib.load(work/f'data{year-int(val)}_{max(0, shift)}.joblib')
            s = predict(df, fitted)
            if shift == 0:
                for k, p in s.items():
                    r = df[['year', 'age', 'jump', 'distance', 'target', 'near']].copy()
                    r[['none', 'short', 'middle', 'far']] = p
                    r['estimate'] = forecast_hours(p, fitted['centers'])
                    r['band'] = conditional(p).argmax(1)+1
                    r['model'] = k
                    risk.append(r)
            for rule in RULES:
                base, ref, _ = backbones(cache, year, a, rule, old)
                cuts = table[(table.year == year) & (table.rule == rule)].set_index('model')
                for delay in (['station1'] if shift == 1 else ['on_time'] if val
                              else ['on_time', 'chain1']):
                    result = run_policy(df, a, s, base, ref, rule, int(delay == 'chain1'), cuts)
                    for name, c, events, changes, edits in result:
                        if val:
                            if name in STRATEGIES:
                                row = cuts.loc[name]
                                assert all(c[k] == row[k] for k in c if k in row.index)
                            continue
                        if name in ('base', 'previous'):
                            key = 'base' if name == 'base' else 'ungated'
                            prior = check.loc[(year, delay, rule, key)]
                            for k in ('n', 'hours', 'hits', 'early', 'two', 'false', 'raw', 'raw_bad'):
                                assert prior[k] == c[k], (year, delay, rule, name, k)
                        tags = dict(year=year, delay=delay, rule=rule, model=name)
                        yearly.append(dict(**tags, **c))
                        ledger.extend(dict(**tags, **e) for e in events)
                        false.extend(dict(**tags, **f) for f in changes)
                        actions.extend(dict(**tags, **x) for x in edits)
    save(yearly, out/'warnings.csv')
    save(ledger, out/'events.csv')
    save(false, out/'false_changes.csv')
    save(actions, out/'actions.csv')
    save(list(paired(pd.DataFrame(yearly))), out/'paired.csv')
    save(pd.concat(risk, ignore_index=True), work/'scores.csv')
    (out/'locked.csv').write_bytes((work/'locked.csv').read_bytes())


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
