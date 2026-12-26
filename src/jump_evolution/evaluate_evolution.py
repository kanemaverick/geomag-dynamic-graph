"""Annual all-hour evaluation against both previous policies."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from cohort import PREV, YEARS, freeze, save
from fit_evolution import scores, context, backbones, overlay, extra, MODES


def paired(table):
    draw = np.random.default_rng(42).integers(0, 10, (5000, 10))
    keys = ['early', 'hits', 'false', 'raw_bad', 'g_false', 'other_false']
    for (delay, rule), group in table[table.year < 2025].groupby(['delay', 'rule']):
        for ref in ['base', 'previous']:
            baseline = group[group.model == ref].set_index('year')[keys]
            for name, part in group.groupby('model'):
                d = part.set_index('year')[keys]-baseline
                assert list(d.index) == list(range(2015, 2025))
                rec = dict(delay=delay, rule=rule, reference=ref, model=name,
                           gaining=(d.early > 0).sum(), losing=(d.early < 0).sum(),
                           more_false=(d.false > 0).sum())
                for key in keys:
                    z = d[key].to_numpy()
                    lo, hi = np.percentile(z[draw].sum(1), [2.5, 97.5])
                    rec.update({key: z.sum(), key+'_lo': lo, key+'_hi': hi,
                                key+'_ex2024': z[:-1].sum()})
                rec['passed'] = (rec['gaining'] >= 2 and (d.iloc[:, :2] >= 0).all().all()
                                 and (d.iloc[:, 2:] <= 0).all().all())
                yield rec


def issue(a, df, s, masks, cuts, rule, lag):
    base, ref, half = masks
    view = context(a, df)
    ctx = freeze.context(view, lag)
    for name in ['previous', 'base', *MODES]:
        mask = base if name == 'base' else ref
        if name in MODES:
            row = cuts.loc[name]
            if not row.fallback:
                risk, eligible = extra(name, df, s, half)
                mask = overlay(ref, df, risk, eligible, row.threshold)
            assert np.all(~ref | mask) and np.all(mask[~view['g']] == ref[~view['g']])
        c, leads, qualified, fa, bad = freeze.evaluate(view, mask, rule, ctx, lag, verify=True)
        early = {e for e, h in leads.items() if h >= 1}
        if name == 'previous':
            reference, start, before, previous = leads, fa, early, bad
        if name in MODES:
            assert previous <= bad
        c.update(gained=len(early-before), lost=len(before-early),
                 new_false=len(fa-start), gone_false=len(start-fa))
        events = []
        for e in sorted(a['events']):
            h = leads.get(e, -1)
            if name == 'previous' or h != reference.get(e, -1):
                events.append(dict(crossing=str(a['time'][e].astype('datetime64[h]')),
                                   prev_h=reference.get(e, -1), lead_h=h, post=e in qualified))
        changes = [dict(issue=str(a['time'][t+1+lag].astype('datetime64[h]')),
                        added=t in fa, post=t in ctx[0]) for t in sorted(fa ^ start)]
        yield name, c, events, changes


def run(cache, work, out):
    out.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    check = pd.read_csv(PREV/'warnings.csv').set_index(['year', 'delay', 'rule', 'model'])
    table = pd.read_csv(work/'locked.csv', float_precision='round_trip')
    yearly, ledger, false, risk = [], [], [], []
    for year in YEARS:
        fitted, follow = joblib.load(work/f'model{year}.joblib')
        for shift in (-1, 0, 1):
            val = shift == -1
            df, a = joblib.load(work/f'input{year-int(val)}_{max(0, shift)}.joblib')
            s = scores(df, fitted)
            if shift == 0:
                public = df[['year', 'jump', 'age', 'offset', 'distance', 'recovery']].copy()
                for k, condition, ok in [('ramp', df.rise >= 2, df.wind_ok),
                                         ('contrast', df.high-df.low >= 5, df.lat_ok),
                                         ('fast', df.fall >= 5, df.fall_ok)]:
                    public[k] = np.where(ok, np.where(condition, 'yes', 'no'), 'missing')
                for k, score in scores(df, follow).items():
                    public[k] = score
                risk.append(public)
            for rule in freeze.RULES:
                masks = backbones(cache, year, a, rule, old)
                cuts = table[(table.year == year) & (table.rule == rule)].set_index('model')
                for delay in (['station1'] if shift == 1 else ['on_time'] if val
                              else ['on_time', 'chain1']):
                    for name, c, events, changes in issue(a, df, s, masks, cuts, rule,
                                                          int(delay == 'chain1')):
                        if val:
                            if name in MODES:
                                row = cuts.loc[name]
                                assert all(c[k] == row[k] for k in c if k in row.index)
                            continue
                        if name in ('base', 'previous'):
                            key = 'base' if name == 'base' else 'ungated'
                            ref = check.loc[(year, delay, rule, key)]
                            for k in ('n', 'hours', 'hits', 'early', 'two', 'false', 'raw', 'raw_bad'):
                                assert ref[k] == c[k], (year, delay, rule, name, k)
                        tags = dict(year=year, delay=delay, rule=rule, model=name)
                        yearly.append(dict(**tags, **c))
                        ledger.extend(dict(**tags, **e) for e in events)
                        false.extend(dict(**tags, **f) for f in changes)
    save(yearly, out/'warnings.csv')
    save(ledger, out/'events.csv')
    save(false, out/'false_changes.csv')
    save(list(paired(pd.DataFrame(yearly))), out/'paired.csv')
    save(pd.concat(risk, ignore_index=True), work/'episodes.csv')
    (out/'locked.csv').write_bytes((work/'locked.csv').read_bytes())


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
