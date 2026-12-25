"""Post-replay controls. No score refit or changes to the main policies."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from policies import YEARS, activate, annual, floor, freeze, predict
from development import outcomes, recovery, condition
from warning_eval import save


def weighted_ap(y, p, w):
    # Evaluate a batch of bootstrap multiplicities, grouping tied scores.
    order = np.argsort(-p)
    ends = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    n = np.cumsum(w[:, order], axis=1)[:, ends]
    tp = np.cumsum(w[:, order]*y[order], axis=1)[:, ends]
    precision = tp/n.clip(min=1)
    return (np.diff(tp, prepend=0, axis=1)*precision).sum(1)/tp[:, -1]


def intervals(pred):
    draw = np.random.default_rng(42).multinomial(10, [.1]*10, 5000)
    for target in ['all', 'vs_recovered']:
        rows = pred[pred.year < 2025]
        if target != 'all':
            rows = rows[(rows.offset > 0) | (rows.recovery == 'recovered')]
        def get(clock):
            return rows[rows.clock == clock].set_index('jump').sort_index()
        initial, update = get('paired_initial'), get('update')
        assert initial.index.equals(update.index)
        y = (update.offset > 0).to_numpy()
        weights = np.vstack([np.ones(len(y)), draw[:, update.year.to_numpy()-2015]])
        keep = (weights[:, y].sum(1) > 0) & (weights[:, ~y].sum(1) > 0)
        def ap(x):
            return weighted_ap(y, x.to_numpy(), weights[keep])
        for pair, delta in [('update_wind', ap(update.wind)-ap(initial.wind)),
                            ('update_regional', ap(update.regional)-ap(initial.regional)),
                            ('add_region_initial', ap(initial.regional)-ap(initial.wind)),
                            ('add_region_update', ap(update.regional)-ap(update.wind))]:
            lo, hi = np.percentile(delta[1:], [2.5, 97.5])
            yield dict(target=target, pair=pair, n=len(y), valid=len(delta)-1,
                       difference=delta[0], lower=lo, upper=hi)


def verify_val(a, scores, rows):
    ctx = freeze.context(a)
    cut = rows.loc[rows.model == 'base', 'threshold'].item()
    rule = rows.iloc[0].rule
    for row in rows.itertuples():
        mask = activate(a, scores, cut, row.model, row.threshold, row.fallback)
        c = freeze.evaluate(a, mask, rule, ctx, verify=True)[0]
        assert all(getattr(row, k) == v for k, v in c.items())


def controls(a, s, val, v, rows):
    rule, year = rows.iloc[0][['rule', 'year']]
    cut = rows.loc[rows.model == 'base', 'threshold'].item()
    verify_val(val, v, rows)
    ctx = freeze.context(val)
    neg = ~np.isin(val['ix'], list(ctx[-1])) & val['g']
    b, _, _, fa, _ = freeze.evaluate(val, v['base'] >= cut, rule, ctx)
    at = freeze.context(a)
    base = s['base'] >= cut
    ref, leads, _, old, _ = freeze.evaluate(a, base, rule, at)
    early = {e for e, h in leads.items() if h >= 1}
    for model in ['base', 'solar', 'joint', 'joint_jump']:
        threshold = floor(v[model], neg)
        keep = (v['base'] >= cut) | (val['g'] & (v[model] >= threshold))
        m, _, _, f, _ = freeze.evaluate(val, keep, rule, ctx, verify=True)
        fallback = bool(f-fa or m['hits'] < b['hits'] or m['early'] < b['early'] or m['raw'] > 104)
        if model == 'joint_jump':
            u = rows[rows.model == 'ungated'].iloc[0]
            assert threshold == u.threshold and fallback == u.fallback
        mask = base if fallback else base | (a['g'] & (s[model] >= threshold))
        c, now, _, new, _ = freeze.evaluate(a, mask, rule, at, verify=True)
        after = {e for e, h in now.items() if h >= 1}
        def dates(events):
            return '|'.join(str(a['time'][e].astype('datetime64[h]')) for e in sorted(events))
        yield dict(year=year, rule=rule, score=model, threshold=threshold, fallback=fallback,
                   d_early=c['early']-ref['early'], d_hits=c['hits']-ref['hits'],
                   d_false=c['false']-ref['false'], d_bad=c['raw_bad']-ref['raw_bad'],
                   new_false=len(new-old), gained=dates(after-early), lost=dates(early-after))


def run(work, out, qc):
    locked = pd.read_csv(out/'locked.csv', float_precision='round_trip')
    warnings = pd.read_csv(out/'warnings.csv')
    rows, desc = [], []
    with np.load(work/'data.npz') as z:
        data = dict(z)
    with np.load(work/'extra.npz') as z:
        extra = dict(z)
    with np.load(qc) as z:
        h = np.hypot(z['B'][:, :, 0], z['B'][:, :, 1])
        grid, lat = z['time'], abs(z['mlat'])
        wind = z['speed']*np.maximum(-z['bz'], 0.)/1000.
    for year in YEARS:
        val = annual(data, year-1)
        a = annual(data if year < 2025 else extra, year)
        fitted = joblib.load(work/f'fit{year}.joblib')
        s, v = predict(a, fitted), predict(val, fitted)
        for rule, sub in locked[locked.year == year].groupby('rule'):
            items = list(controls(a, s, val, v, sub))
            obs = warnings[(warnings.delay == 'on_time') & (warnings.year == year)
                           & (warnings.rule == rule)].set_index('model')
            for k in ('early', 'hits', 'false'):
                assert items[-1]['d_'+k] == obs.loc['ungated', k]-obs.loc['base', k]
            rows.extend(items)
        if year >= 2025:
            continue
        for j, offset in outcomes(a, a['jumps']).items():
            if offset == 1:
                continue
            t = np.searchsorted(grid, a['time'][j])
            delta = (h[t+1]-h[t])[lat <= 60]
            good = np.isfinite(delta)
            down = 'missing' if good.sum() < 10 else str((delta[good] < 0).mean() >= .7)
            i = np.searchsorted(a['ix'], j)
            assert np.allclose(a['electric'][i:i+2], wind[t:t+2], equal_nan=True)
            desc.append(dict(year=year, drive1=condition(wind[t+1:t+2]), down=down,
                             shape=recovery(a['field'], j), positive=int(offset > 0),
                             next3=int(2 <= offset <= 4), early=int(3 <= offset <= 4),
                             by3=int(0 < offset <= 3), by6=int(0 < offset <= 6),
                             recovered=int(offset == 0 and recovery(a['field'], j) == 'recovered')))
    save(rows, out/'control.csv')
    d = pd.DataFrame(desc)
    groups = []
    for scope, table in [('2015-24', d), *d.groupby('year')]:
        for key in ['drive1', 'down', 'shape']:
            for flag, block in table.groupby(key):
                counts = block[['positive', 'by3', 'by6', 'next3', 'early', 'recovered']].sum()
                groups.append(dict(scope=scope, group=key, level=flag, n=len(block), **counts))
    save(groups, out/'checks.csv')
    save(list(intervals(pd.read_csv(out/'risk_scores.csv'))), out/'intervals.csv')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
