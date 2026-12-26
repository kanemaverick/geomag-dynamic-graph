"""Paired replay, independent of calibration. No observation rows are exported."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from catalog import Catalog
from stage import phase
from models import segment
from verify import score

PAIRS = [('lr_signal', 'lr_base'), ('lr_values', 'lr_signal'),
         ('lr_values', 'lr_base'), ('lr_values', 'lr_mask'), ('lr_mask', 'lr_base'),
         ('g_identity', 'g_base'), ('g_mask', 'g_base'), ('g_identity', 'g_mask'),
         ('g_static', 'g_identity'), ('g_dynamic', 'g_identity'),
         ('g_dynamic', 'g_static'), ('g_dynamic', 'g_base')]
NAMES = sorted({m for pair in PAIRS for m in pair})
GROUPS = {'all': ['all'], 'year': [], 'driver': ['icme', 'stream', 'mixed', 'unknown'],
          'ic_part': ['none', 'ejecta', 'sheath', 'ejecta+sheath'],
          'stream_part': ['none', 'hss', 'interface_candidate'],
          'narrow': ['icme', 'stream', 'mixed', 'unknown'],
          'phase': ['small', 'disturbed', 'deepening'],
          'bz': ['south', 'other', 'missing'], 'coverage': ['high', 'low'],
          'ssc': ['recent', 'unmatched']}


def state(a):
    p = phase(a['dst'])
    def label(t):
        b = a['bz'][t-2:t+1]
        z = 'missing' if not np.isfinite(b).all() else 'south' if (b < 0).all() else 'other'
        coverage = np.isfinite(a['delta'][t]).mean()
        return dict(phase=['small', 'disturbed', 'deepening'][p[t]], bz=z,
                    coverage='high' if coverage >= .8 else 'low')
    return label


def blocks(times, months):
    idx = np.array([int(t[:4])*12 + int(t[5:7]) for t in times])
    return np.array([idx == i for i in months], dtype=int)


def paired(diff, by_month, resample):
    n = len(diff)
    if not n:
        return dict(delta_pp=None, lo=None, hi=None, months=0, sparse=True)
    total = by_month.sum(1)
    n_month = int((total > 0).sum())
    den = resample @ total
    numerator = resample @ (by_month @ diff)
    good = den > 0
    lo, hi = np.percentile(100*numerator[good]/den[good], [2.5, 97.5])
    return dict(delta_pp=100*diff.mean(), lo=lo, hi=hi, months=n_month,
                sparse=n < 10 or n_month < 5 or np.count_nonzero(diff) < 5)


def run(qc, extra, work, dest):
    val = pd.read_csv(work/'thresholds.csv', float_precision='round_trip')
    assert len(val) == 46 and not val.duplicated(['model', 'rule']).any()
    sup = work/'supplement'
    val = pd.concat([val, pd.read_csv(sup/'signal.csv', float_precision='round_trip')])
    totals, ledger, groups, contrasts, catalog, rapid, false_log = [], [], [], [], [], [], []
    for period, path, start, stop in [('main', qc, 2023, 2025), ('extra', extra, 2025, 2026)]:
        a = segment(path, start, stop)
        events = a['events']
        cat = Catalog(work, start)
        label = state(a)
        def stamp(i):
            return str(a['time'][i])
        def tags(t, info):
            last = max((x for x in cat.ssc if t-24 <= x <= t), default=None)
            return dict(year=stamp(t)[:4], **cat.classify(t), **label(info),
                        ssc='recent' if last is not None else 'unmatched',
                        ssc_gap_min=round((t-last)*60) if last is not None else None)
        meta = [dict(period=period, event=stamp(e), **tags(e, e-2)) for e in events]
        catalog.extend(meta)
        gap = np.array([r['ssc_gap_min'] if r['ssc_gap_min'] is not None else np.nan
                        for r in meta])
        ssc_bins = np.array([int(np.floor(v)) for v in cat.ssc if 0 <= v < len(a['time'])])
        sfe_bins = np.array([int(np.floor(v)) for v in cat.sfe if 0 <= v < len(a['time'])-3])
        eligible = np.isin(sfe_bins, a['ix'])
        near = np.isin(sfe_bins[:, None]+[1, 2, 3], events).any(1)
        eligible_times = set(a['ix'])
        rapid.append(dict(period=period, ssc=len(ssc_bins), linked=np.isfinite(gap).sum(),
                          before_possible=sum(any((e-h-1 in eligible_times) and h*60 > dt
                                                     for h in (1, 2)) for e, dt in zip(events, gap)), sfe=len(sfe_bins),
                          sfe_followed=near.sum(), sfe_at_risk=eligible.sum(),
                          at_risk_followed=(near & eligible).sum(), risk_rows=len(a['ix']),
                          risk_positive=np.isin(a['ix'][:, None]+[1, 2, 3], events).any(1).sum()))
        months = range(start*12+1, stop*12+1)
        by_month = blocks([r['event'] for r in meta], months)
        m = len(months)
        draws = np.random.default_rng(42).multinomial(m, np.ones(m)/m, size=5000)
        cache = {}
        for case, late, lag in [('normal', 0, 0), ('station1', 1, 0), ('chain1', 0, 1)]:
            with np.load(sup/f'{period}{late}.npz') as vectors:
                for rule in ['cool3', 'merge24']:
                    key = dict(period=period, case=case, rule=rule)
                    leads, alarms = {}, {}
                    for row in val[val.rule == rule].itertuples():
                        name = row.model
                        mask = vectors[name] >= row.threshold
                        hit, false = score(a, mask, rule, lag)
                        v = np.array([hit.get(e, -1) for e in events])
                        early = v >= 1
                        totals.append(dict(**key, model=name, n=len(v), hours=len(mask),
                                           raw=mask.sum(), early=early.sum(), two=(v == 2).sum(),
                                           hits=len(hit), missed=len(v)-len(hit), false=len(false),
                                           mean_lead=v[v >= 0].mean() if hit else None,
                                           before_ssc=(early & (60*v > gap)).sum(),
                                           after_ssc=(early & (60*v <= gap)).sum()))
                        if name not in NAMES:
                            continue
                        leads[name] = v
                        alarms[name] = []
                        for t in false:
                            if t not in cache:
                                cache[t] = tags(t, t)
                            alarms[name].append(cache[t])
                            if case == 'normal':
                                false_log.append(dict(**key, model=name, first_bin=stamp(t), **cache[t]))
                    for i, e in enumerate(events):
                        ledger.append(dict(**key, event=stamp(e), **{k: leads[k][i] for k in NAMES}))
                    for axis, levels in GROUPS.items():
                        for level in levels or [str(y) for y in range(start, stop)]:
                            def selected(item):
                                return axis == 'all' or item[axis] == level
                            select = np.array([selected(row) for row in meta])
                            section = dict(**key, axis=axis, level=level, n=select.sum())
                            for name, vec in leads.items():
                                z = vec[select]
                                groups.append(dict(**section, model=name, early=(z >= 1).sum(),
                                                   two=(z == 2).sum(), hits=(z >= 0).sum(),
                                                   missed=(z < 0).sum(),
                                                   mean_lead=z[z >= 0].mean() if (z >= 0).any() else None,
                                                   false=sum(map(selected, alarms[name]))))
                            for left, right in PAIRS:
                                x = (leads[left][select] >= 1).astype(int)
                                y = (leads[right][select] >= 1).astype(int)
                                diff = x-y
                                contrasts.append(dict(**section, model=left, reference=right,
                                                      gains=(diff == 1).sum(), losses=(diff == -1).sum(),
                                                      **paired(diff, by_month[:, select], draws)))
    dest.mkdir(exist_ok=True, parents=True)
    for name, data in [('summary', totals), ('events', catalog), ('leads', ledger),
                       ('groups', groups), ('paired', contrasts), ('rapid', rapid),
                       ('false_alerts', false_log)]:
        pd.DataFrame(data).to_csv(dest/(name+'.csv'), index=False, lineterminator='\n',
                                  float_format='%.4f')
        print(name, len(data))
    for f in ('signal.csv', 'coverage.csv', 'ranking.csv'):
        (dest/f).write_bytes((sup/f).read_bytes())
    for f in ('sources.csv', 'thresholds.csv'):
        (dest/f).write_bytes((work/f).read_bytes())


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
