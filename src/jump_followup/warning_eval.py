"""Evaluate the frozen annual policies. Write event summaries, never observations."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from policies import YEARS, activate, annual, freeze, predict, prepare, signals


def save(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator='\n')


def paired(table):
    draw = np.random.default_rng(42).integers(0, 10, (5000, 10))
    keys = ['early', 'hits', 'false', 'raw_bad', 'g_false', 'other_false']
    for (delay, rule), group in table[table.year < 2025].groupby(['delay', 'rule']):
        base = group[group.model == 'base'].set_index('year')[keys]
        for name, part in group.groupby('model'):
            d = part.set_index('year')[keys]-base
            assert list(d.index) == list(range(2015, 2025))
            result = dict(delay=delay, rule=rule, model=name,
                          gaining=int((d.early > 0).sum()), losing=int((d.early < 0).sum()),
                          more_false=int((d.false > 0).sum()), new_false=part.new_false.sum(),
                          lost_false=part.lost_false.sum())
            for key in keys:
                z = d[key].to_numpy()
                lo, hi = np.percentile(z[draw].sum(1), [2.5, 97.5])
                result.update({key: z.sum(), key+'_lo': lo, key+'_hi': hi})
            result['total_pass'] = (d.early.sum() > 0 and d.hits.sum() >= 0
                                    and (d.iloc[:, 2:].sum() <= 0).all())
            result['annual_pass'] = (result['total_pass'] and result['gaining'] >= 2
                                     and (d.iloc[:, :2] >= 0).all().all()
                                     and (d.iloc[:, 2:] <= 0).all().all())
            yield result


def compare(a, scores, cuts, delay):
    lag = int(delay == 'chain1')
    ctx = freeze.context(a, lag)
    for rule, rows in cuts.groupby('rule'):
        base_cut = rows.loc[rows.model == 'base', 'threshold'].item()
        assert rows.iloc[0].model == 'base'
        for row in rows.itertuples():
            mask = activate(a, scores, base_cut, row.model, row.threshold, row.fallback)
            counts, leads, qualified, fa, bad = freeze.evaluate(
                a, mask, rule, ctx, lag=lag, verify=True)
            early = {e for e, h in leads.items() if h >= 1}
            if row.model == 'base':
                before, start, base_leads = early, fa, leads
            key = dict(year=row.year, delay=delay, rule=rule, model=row.model)
            metric = dict(**key, **counts, gained=len(early-before), lost=len(before-early),
                          new_false=len(fa-start), lost_false=len(start-fa))
            stamp = lambda e: str(a['time'][e].astype('datetime64[h]'))
            events = [dict(**key, crossing=stamp(e), base_h=base_leads.get(e, -1),
                           lead_h=leads.get(e, -1), post=e in qualified)
                      for e in sorted(a['events'])
                      if row.model == 'base' or leads.get(e) != base_leads.get(e)]
            changes = [dict(**key, issue=stamp(t+1+lag), added=t in fa, post=t in ctx[0])
                       for t in sorted(fa ^ start)]
            yield metric, events, changes


def run(qc, extra, work, out):
    out.mkdir(exist_ok=True, parents=True)
    locked = pd.read_csv(work/'locked.csv', float_precision='round_trip')
    metrics, events, changes = [], [], []
    for path, first, stop in [(qc, 2012, 2025), (extra, 2025, 2026)]:
        raw = signals.segment(path, first, stop)
        if first == 2012:
            with np.load(work/'data.npz') as z:
                normal = dict(z)
        else:
            normal = prepare(raw)
            np.savez(work/'extra.npz', **normal)
        late = prepare(raw, 1)
        for year in range(max(first, 2015), stop):
            model = joblib.load(work/f'fit{year}.joblib')
            for lag, data in enumerate([normal, late]):
                a = annual(data, year, lag)
                s = predict(a, model)
                for delay in (['station1'] if lag else ['on_time', 'chain1']):
                    for c, e, f in compare(a, s, locked[locked.year == year], delay):
                        metrics.append(c)
                        events.extend(e)
                        changes.extend(f)
    table = pd.DataFrame(metrics)
    assert len(table) == len(YEARS)*36
    save(table, out/'warnings.csv')
    save(events, out/'events.csv')
    save(changes, out/'false_changes.csv')
    save(list(paired(table)), out/'paired.csv')
    (out/'locked.csv').write_bytes((work/'locked.csv').read_bytes())


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
