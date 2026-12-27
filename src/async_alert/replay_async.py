"""Evaluate without changing any fitted model or validation decision."""
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from align_data import CASES, YEARS, RULES, HERE, save
from lock_async import Fold, FIXED, GUARDED

METRICS = ['early','hits','false','raw_bad','g_false','other_false','stale']
MAIN = ('dst1', 'rotating')


def paired(table):
    draw = np.random.default_rng(42).integers(0, 10, (5000, 10))
    for (case, rule), block in table[table.year < 2025].groupby(['case', 'rule']):
        for ref in ('asof', 'wait'):
            base = block[block.model == ref].set_index('year')[METRICS]
            for name, g in block.groupby('model'):
                diff = g.set_index('year')[METRICS]-base
                assert list(diff.index) == list(range(2015, 2025))
                tag = dict(case=case, rule=rule, reference=ref, model=name,
                           gaining=(diff.early > 0).sum(), losing=(diff.early < 0).sum(),
                           more_false=(diff.false > 0).sum(), fewer_hits=(diff.hits < 0).sum())
                for key in METRICS:
                    v = diff[key].to_numpy()
                    lo, hi = np.percentile(v[draw].sum(1), [2.5, 97.5])
                    tag.update({key: v.sum(), key+'_lo': lo, key+'_hi': hi,
                                key+'_ex2024': v[:-1].sum()})
                tag['passed'] = (tag['gaining'] >= 2 and (diff.iloc[:, :2] >= 0).all().all()
                                 and (diff.iloc[:, 2:6] <= 0).all().all())
                yield tag


def stamp(f, i):
    return str(f['time'][i].astype('datetime64[h]'))


def error_summary(fold, case):
    f = fold.f
    delayed = f['ok'] & (f['d'] > 0)
    for name, error in fold.errors.items():
        for age in np.unique(f['d'][delayed]):
            ix = f['d'][delayed] == age
            e = error[ix]
            late = f['stale'][delayed][ix]
            truth = f['truth'][delayed][ix]
            y = f['y'][delayed][ix]
            yield dict(case=case, year=fold.year, model=name, age=age, n=len(e),
                       abs_error=np.abs(e).sum(), sq_error=e@e, stale=late.sum(),
                       estimated_below=(truth+e <= -50).sum(), lead_rows=(y >= 1).sum(),
                       early_abs=np.abs(e[y >= 1]).sum())


def comparisons(table):
    old = pd.read_csv(HERE.parent/'arrival_delay'/'tables'/'warnings.csv')
    old = old[old.model == 'previous'].set_index(['case','year','rule'])
    for case, ref, model in [('live','on_time','asof'), ('chain1','chain1','wait'),
                             ('station1','station1','asof'), ('dst1','chain1','wait'),
                             ('wind1','chain1','wait'), ('station1','chain1','wait'),
                             ('dst2','chain2','wait')]:
        for r in table[(table.case == case) & (table.model == model)].itertuples():
            before = old.loc[ref,r.year,r.rule]
            dif = {k: getattr(r,k)-before[k] for k in ('early','hits','false','raw','raw_bad','stale')}
            if case != 'station1' or model != 'asof':
                assert not any(dif.values()), (case, r.year, dif)
            yield dict(case=case, reference=ref, model=model, rule=r.rule, year=r.year, **dif)


def run(cache, work, out):
    out.mkdir(exist_ok=True, parents=True)
    locked = pd.read_csv(work/'locked.csv', float_precision='round_trip')
    print('Locked', hashlib.sha256((work/'locked.csv').read_bytes()).hexdigest(), flush=True)
    rows, events, errors, changes, audits = [], [], [], [], []
    for case in CASES:
        for year in YEARS:
            val = Fold(cache, work, case, year, True)
            test = Fold(cache, work, case, year)
            f = test.f
            errors.extend(error_summary(test, case))
            for rule in RULES:
                cuts = locked[(locked.year == year) & (locked.rule == rule)
                              & (locked.case == case)].set_index('model')
                for fold in (val, test):
                    fold.set_rule(rule)
                for name, row in cuts.iterrows():
                    mask = val.mask(name, row.threshold, row.fallback)
                    c = val.evaluate(mask, name, True)[0]
                    assert all(row[k] == v for k, v in c.items())
                baseline = test.evaluate(test.mask('asof'), 'asof')
                before = {e for e,h in baseline[1].items() if h >= 1}
                for name in (*FIXED, *GUARDED):
                    fb = False
                    if name in GUARDED:
                        row = cuts.loc[name]
                        fb = row.fallback
                        mask = test.mask(name, row.threshold, fb)
                    else:
                        mask = test.mask(name)
                    c, lead, fa = test.evaluate(mask, name, True)
                    tag = dict(case=case, year=year, rule=rule, model=name)
                    after = {e for e,h in lead.items() if h >= 1}
                    rows.append(dict(**tag, fallback=fb, **c, gained=len(after-before),
                                     lost=len(before-after), new_false=len(fa-baseline[2]),
                                     gone_false=len(baseline[2]-fa)))
                    if case not in MAIN or name not in ('wait','asof','ridge','guard','direct43','veto'):
                        continue
                    for e in f['events']:
                        h, old = lead.get(e, -1), baseline[1].get(e, -1)
                        if name == 'asof' or h != old:
                            events.append(dict(**tag, crossing=stamp(f,e), asof_h=old, lead_h=h,
                                               issue=stamp(f,e-h) if h >= 0 else ''))
                    for t in sorted(fa ^ baseline[2]):
                        changes.append(dict(**tag, issue=stamp(f,t), added=t in fa,
                                            post=t in test.calendar.gate))
            # All simulated hours, including no-event gaps and non-alert times.
            seen = f['ok'] & (f['d'] > 0)
            stale = f['stale'][seen]
            risk = test.p['risk'][seen]
            audits.append(dict(case=case, year=year, hours=len(f['k']), eligible=f['ok'].sum(),
                               wait_hours=f['common'].sum(), gaps=(f['lag'] > 0).sum(),
                               delayed=seen.sum(), late_crossing=stale.sum(),
                               flagged=(risk >= .5).sum(), caught=((risk >= .5) & stale).sum(),
                               sq_error=((risk-stale)**2).sum()))
        print('Replayed', case, flush=True)
    table = pd.DataFrame(rows)
    for name, data in [('warnings',table), ('events',events), ('false_changes',changes),
                       ('coverage',audits), ('gap_error',errors), ('paired',list(paired(table))),
                       ('previous',list(comparisons(table)))]:
        save(data, out/(name+'.csv'))
    for file in ('folds.csv','locked.csv'):
        (out/file).write_bytes((work/file).read_bytes())


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
