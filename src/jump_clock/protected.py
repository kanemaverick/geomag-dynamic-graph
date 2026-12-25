"""Post-replay attribution, separate from the primary acceptance tables."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from clock_data import PREV, YEARS, backbones, context, freeze, save
from fit_clock import predict, decide
from interference import blocked
from evaluate_evolution import paired
from replay_clock import stamp


def protected(name, ref, base, df, p, row):
    mask, _ = decide(ref, df.row.to_numpy(), p, name, row.threshold, row.fallback)
    return mask | (ref & ~base)


def run(cache, work, out):
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    cuts = pd.read_csv(work/'locked.csv', float_precision='round_trip')
    summaries, events, cases, combo = [], [], [], []
    for year in YEARS:
        fitted = joblib.load(work/f'fit{year}.joblib')
        fallback = {}
        for shift in (-1, 0, 1):
            val = shift == -1
            df, a = joblib.load(work/f'data{year-int(val)}_{max(0, shift)}.joblib')
            p = predict(df, fitted)['full']
            view = context(a, df)
            if shift == 0:
                flag = ((df.age == 4) & (df.rise >= 2) & (df.fall >= 5))
                for i in np.flatnonzero(flag):
                    r = df.iloc[i]
                    combo.append(dict(year=year, jump=r.jump, distance=r.distance, actual=r.target,
                                      short=p[i, 1], middle=p[i, 2], far=p[i, 3], none=p[i, 0],
                                      conditional_band=1+p[i, 1:].argmax()))
            for rule in freeze.RULES:
                base, ref, _ = backbones(cache, year, a, rule, old)
                rows = cuts[(cuts.year == year) & (cuts.rule == rule)].set_index('model')
                for delay in (['station1'] if shift == 1 else ['on_time'] if val
                              else ['on_time', 'chain1']):
                    lag = int(delay == 'chain1')
                    ctx = freeze.context(view, lag)
                    b, before, _, start, _ = freeze.evaluate(view, ref, rule, ctx, lag, verify=True)
                    if rule == 'cool3' and not val and delay == 'on_time':
                        lost = blocked(a['events'], a['ix'][ref])
                        for e, (suppressed, earlier) in lost.items():
                            cases.append(dict(year=year, crossing=stamp(a, e), prev_h=before.get(e, -1),
                                              suppressed=stamp(a, suppressed+1), blocker=stamp(a, earlier+1),
                                              actionable=earlier in ctx[0], post=suppressed in ctx[0]))
                    for name in ['base', 'previous', 'full', 'short_only']:
                        mask = base if name == 'base' else ref
                        key = (name, rule)
                        if name in rows.index:
                            if val or not fallback[key]:
                                mask = protected(name, ref, base, df, p, rows.loc[name])
                        c, leads, _, fa, _ = freeze.evaluate(view, mask, rule, ctx, lag, verify=True)
                        if val:
                            fallback[key] = bool(rows.loc[name].fallback
                                                 or fa-start or c['hits'] < b['hits']
                                                 or c['early'] < b['early'] or c['raw_bad'] > b['raw_bad']
                                                 or c['raw'] > 104) if name in rows.index else False
                            continue
                        tags = dict(year=year, delay=delay, rule=rule, model=name)
                        summaries.append(dict(**tags, **c, fallback=fallback[key],
                                              new_false=len(fa-start), gone_false=len(start-fa),
                                              held=(ref & ~mask).sum(), added=(mask & ~ref).sum()))
                        if name in rows.index:
                            for e in sorted(a['events']):
                                if before.get(e) != leads.get(e):
                                    events.append(dict(**tags, crossing=stamp(a, e),
                                                       prev_h=before.get(e, -1), lead_h=leads.get(e, -1)))
    save(summaries, out/'protected.csv')
    save(list(paired(pd.DataFrame(summaries))), out/'protected_pairs.csv')
    save(events, out/'protected_events.csv')
    save(cases, out/'blocked.csv')
    save(combo, out/'dual_signal.csv')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
