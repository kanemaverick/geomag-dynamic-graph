"""Annual deployment replay. Never select a threshold on the evaluation year."""
import sys
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from arrival_data import YEARS, SCENARIOS, BATCH, save
from dispatch_score import RULES
from lock_arrival import Fold, CANDIDATES

STRESS = {'under_chain': ('chain1', 'chain2'), 'under_both': ('station1', 'both'),
          'under_station': ('chain1', 'both')}
METRICS = ['early', 'hits', 'false', 'raw_bad', 'g_false', 'other_false', 'stale']


def pair(table):
    draw = np.random.default_rng(42).integers(0, 10, (5000, 10))
    for (case, rule), block in table[table.year < 2025].groupby(['case', 'rule']):
        for ref in ('previous', 'seventh'):
            before = block[block.model == ref].set_index('year')[METRICS]
            for name, g in block.groupby('model'):
                dif = g.set_index('year')[METRICS]-before
                assert list(dif.index) == list(range(2015, 2025))
                tag = dict(case=case, rule=rule, reference=ref, model=name,
                           gaining=(dif.early > 0).sum(), losing=(dif.early < 0).sum(),
                           more_false=(dif.false > 0).sum(), fewer_hits=(dif.hits < 0).sum())
                for key in METRICS:
                    v = dif[key].to_numpy()
                    lo, hi = np.percentile(v[draw].sum(1), [2.5, 97.5])
                    tag.update({key: v.sum(), key+'_lo': lo, key+'_hi': hi,
                                key+'_ex2024': v[:-1].sum()})
                tag['passed'] = (tag['gaining'] >= 2 and (dif.iloc[:, :2] >= 0).all().all()
                                 and (dif.iloc[:, 2:6] <= 0).all().all())
                yield tag


def stamp(a, t):
    return str(a['time'][t].astype('datetime64[h]'))


def run(cache, clock, batch, work, out):
    out.mkdir(exist_ok=True, parents=True)
    locked = pd.read_csv(work/'locked.csv', float_precision='round_trip')
    print('Locked', hashlib.sha256((work/'locked.csv').read_bytes()).hexdigest(), flush=True)
    old = pd.read_csv(BATCH/'tables'/'warnings.csv').set_index(['year', 'delay', 'rule', 'model'])
    table, events, false, reference_checks = [], [], [], []
    cases = {k: (k, k) for k in SCENARIOS}
    for case, (training, actual) in {**cases, **STRESS}.items():
        s, d = SCENARIOS[actual]
        for year in YEARS:
            val = Fold(cache, clock, batch, work, training, year, val=True) if case in cases else None
            f = Fold(cache, clock, batch, work, training, year, actual=actual)
            for rule in RULES:
                cuts = locked[(locked.year == year) & (locked.rule == rule)
                              & (locked.case == training)].set_index('model')
                if val:
                    val.baseline(rule)
                    for name, row in cuts.iterrows():
                        mask = val.mask(name, row.threshold, row.fallback)
                        counts = val.cal.score(mask, rule, True)[0]
                        assert all(row[k] == v for k, v in counts.items())
                baseline = f.baseline(rule)
                ref_lead, ref_fa = baseline[1:]
                before = {e for e, h in ref_lead.items() if h >= 1}
                for name in ('previous', 'seventh', *CANDIDATES):
                    if name in CANDIDATES:
                        row = cuts.loc[name]
                        mask = f.mask(name, row.threshold, row.fallback)
                        fallback = row.fallback
                    else:
                        mask = f.mask(name)
                        fallback = False
                        if name == 'seventh':
                            z = f.decisions
                            fallback = z[(z.year == year) & (z.rule == rule)
                                         & (z.model == 'low_normal')].fallback.item()
                    m, lead, fa = f.cal.score(mask, rule, True)
                    if actual in ('on_time', 'station1', 'chain1') and name not in CANDIDATES:
                        key = 'low_normal' if name == 'seventh' else 'previous'
                        orig = old.loc[year, actual, rule, key]
                        delta = {k: m[k]-orig[k] for k in ('early', 'hits', 'raw', 'false', 'raw_bad')}
                        if d == 0:
                            assert not any(delta.values())
                        reference_checks.append(dict(case=case, year=year, rule=rule, model=name, **delta))
                    tag = dict(case=case, year=year, rule=rule, model=name)
                    after = {e for e, h in lead.items() if h >= 1}
                    table.append(dict(**tag, s=s, d=d, fallback=fallback, **m,
                                      gained=len(after-before), lost=len(before-after),
                                      new_false=len(fa-ref_fa), gone_false=len(ref_fa-fa),
                                      added=(mask & ~f.ref).sum(), removed=(f.ref & ~mask).sum()))
                    if case not in ('station1', 'chain1') or name not in (
                            'previous', 'seventh', 'bridge', 'strict', 'jump26', 'replace'):
                        continue
                    for e in f.a['events']:
                        if name == 'previous' or lead.get(e) != ref_lead.get(e):
                            h = lead.get(e, -1)
                            events.append(dict(**tag, crossing=stamp(f.a, e), prev_h=ref_lead.get(e, -1),
                                               lead_h=h, issue=stamp(f.a, e-h) if h >= 0 else '',
                                               latest=stamp(f.a, e-h-1-d) if h >= 0 else '',
                                               station=stamp(f.a, e-h-1-d-s) if h >= 0 else ''))
                    for t in sorted(fa ^ ref_fa):
                        false.append(dict(**tag, issue=stamp(f.a, t), added=t in fa,
                                          stale=t in f.cal.stale, post=t in f.cal.gate))
        print('Replayed', case, flush=True)
    summary = pd.DataFrame(table)
    save(summary, out/'warnings.csv')
    save(list(pair(summary)), out/'paired.csv')
    save(events, out/'events.csv')
    save(false, out/'false_changes.csv')
    save(reference_checks, out/'boundary.csv')
    for file in ('folds.csv', 'locked.csv'):
        (out/file).write_bytes((work/file).read_bytes())


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
