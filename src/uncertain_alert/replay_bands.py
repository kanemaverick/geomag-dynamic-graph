"""Evaluate the frozen rules, including failed warnings in quiet time."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
from fit_bands import PRIOR, CASES, ARMS, YEARS, RULES, save
from policy_bands import Replay, FIXED, SPANS
from lookahead import classify
from reasons import audit, bucket
from year_review import review

MAIN = ('dst1','dst2')
TRACK = ('asof','guard','veto','station_three','wind_matched','station_fixed','station_band')
METRICS = ['early','hits','false','raw_bad','g_false','other_false','stale']



def paired(table):
    draw = np.random.default_rng(42).integers(0, 10, (5000, 10))
    for (case, rule), block in table[table.year < 2025].groupby(['case', 'rule']):
        for ref in ('asof', 'guard'):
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
                alt = review(diff.reset_index().to_dict('records'))
                assert tag['passed'] == alt['passed'] and tag['gaining'] == alt['gain_years']
                tag.update(fail_years=alt['fail_years'], min_leave=alt['min_leave'])
                yield tag


def stamp(f, i):
    return str(f['time'][i].astype('datetime64[h]'))


def interval_rows(fold):
    f, use = fold.f, fold.use
    truth, lead = f['truth'][use], f['y'][use]
    labels = classify(f['events'], f['issue'][use], len(f['time'])-1)
    for arm, obj in fold.arms.items():
        level, lo, hi = obj['level'], obj['lo'], obj['hi']
        groups = dict(all=np.ones(len(level),bool), deep=level <= -30, early=lead >= 1,
                      near=(labels >= 0) & (labels <= 2), soon=labels == 3,
                      later=labels == 4, none=labels == 5)
        for group, ix in groups.items():
            yield dict(case=fold.case, year=fold.year, arm=arm, group=group, n=ix.sum(),
                       covered=((lo <= truth) & (truth <= hi) & ix).sum(),
                       abs_error=np.abs(truth-level)[ix].sum(), width=(hi-lo)[ix].sum(),
                       time_pass=(obj['score'][ix] >= .50).sum(),
                       crosses=((lo <= -50) & (hi > -50) & ix).sum())


def masks(fold, cuts, old):
    for name in ('asof','guard','veto'):
        back = name == 'guard' and bool(old)
        yield name, back, fold.mask('veto' if name == 'guard' else name, fallback=back)
    for arm in ARMS:
        for name in FIXED:
            yield arm+'_'+name, False, fold.policy(arm,name)
        for name in SPANS:
            r = cuts.loc[arm,name]
            yield arm+'_'+name, r.fallback, fold.policy(arm,name,r.cut,r.fallback)
    r = cuts.loc['station','three']
    yield 'wind_matched', r.fallback, fold.policy('wind','three',r.cut,r.fallback)


def evaluate(fold, name, mask):
    f = fold.f
    c, lead, fa = fold.evaluate(mask,name)
    raw = f['issue'][mask].tolist()
    events = f['events'].tolist()
    early = {e for e,h in lead.items() if h >= 1}
    bad = set(raw)-fold.calendar.window
    blocked = {e for e in events if {e-1,e-2}.intersection(raw)}-early
    assert (lead,fa,bad,blocked) == audit(events,raw,fold.rule)
    assert set(f['issue'][mask & f['stale']]) <= bad
    c['blocked'] = len(blocked)
    labels = classify(f['events'],f['issue'][mask],len(f['time'])-1)
    for v, field in [(3,'soon'),(4,'later'),(5,'none')]:
        c[field] = int((labels == v).sum())
        assert c[field] == sum(bucket(events,t) == field for t in bad if t+23 < len(f['time']))
    c['edge'] = sum(t+23 >= len(f['time']) for t in bad)
    assert sum(c[k] for k in ('soon','later','none','edge')) == c['raw_bad']
    return c, lead, fa


def run(cache,source,work,out):
    out.mkdir(exist_ok=True,parents=True)
    print('Locked',hashlib.sha256((work/'locked.csv').read_bytes()).hexdigest(),flush=True)
    locks = pd.read_csv(work/'locked.csv',float_precision='round_trip')
    prior = pd.read_csv(PRIOR/'tables'/'warnings.csv').set_index(['case','year','rule','model'])
    guard = pd.read_csv(PRIOR/'tables'/'locked.csv').set_index(['case','year','rule','model'])
    table, events, false, intervals = [], [], [], []
    for case in CASES:
        for year in YEARS:
            fold = Replay(cache,source,work,case,year)
            f = fold.f
            intervals.extend(interval_rows(fold))
            for rule in RULES:
                fold.set_rule(rule)
                sub = locks[(locks.case == case) & (locks.year == year) & (locks.rule == rule)]
                cuts = sub.set_index(['arm','model']).sort_index()
                back = guard.loc[(case,year,rule,'guard'),'fallback']
                for name,fb,mask in masks(fold,cuts,back):
                    c, lead, fa = evaluate(fold,name,mask)
                    tag = dict(case=case,year=year,rule=rule,model=name)
                    if name in ('guard','asof','veto','station_point'):
                        prev = 'ridge' if name == 'station_point' else name
                        row = prior.loc[case,year,rule,prev]
                        assert all(row[k] == c[k] for k in c if k in row.index)
                    early = {e for e,h in lead.items() if h >= 1}
                    if name == 'asof':
                        ref, first, before = lead, fa, early
                    table.append(dict(**tag, fallback=fb, **c, gained=len(early-before),
                                      lost=len(before-early), new_false=len(fa-first),
                                      gone_false=len(first-fa)))
                    if case not in MAIN or name not in TRACK:
                        continue
                    for e in f['events']:
                        h, old = lead.get(e,-1), ref.get(e,-1)
                        if name == 'asof' or h != old:
                            events.append(dict(**tag, crossing=stamp(f,e), asof_h=old, lead_h=h,
                                               issue=stamp(f,e-h) if h >= 0 else ''))
                    for t in sorted(fa ^ first):
                        false.append(dict(**tag,issue=stamp(f,t),added=t in fa,
                                          post=t in fold.calendar.gate))
        print('Replayed',case,flush=True)
    w = pd.DataFrame(table)
    for name,rows in [('warnings',w),('events',events),('false_changes',false),
                      ('intervals',intervals),('paired',list(paired(w)))]:
        save(rows,out/(name+'.csv'))
    for file in ('folds.csv','locked.csv','validation.csv'):
        (out/file).write_bytes((work/file).read_bytes())


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
