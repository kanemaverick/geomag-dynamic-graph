"""Post-replay diagnostic. Disable the shared station add-on at inference."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from policy_bands import Replay, combine, save, YEARS, RULES
from replay_bands import MAIN, evaluate, paired
from check_lock import oracle, self_check


def verify(out):
    assert self_check()
    locks = pd.read_csv(out/'locked.csv',float_precision='round_trip')
    validation = pd.read_csv(out/'validation.csv',float_precision='round_trip')
    key = ['case','arm','rule']
    assert len(locks) == 660 and len(validation) == 1540
    assert not locks.duplicated(key+['year','model']).any()
    assert not validation.duplicated(key+['year','cut']).any()
    assert (validation.g_false+validation.other_false == validation.false).all()
    archive = {tag:g.to_dict('records') for tag,g in validation.groupby(key)}
    for r in locks.itertuples():
        rows = archive[r.case,r.arm,r.rule]
        assert len(rows) == 77
        assert oracle(rows,r.year,r.model) == r.cut and r.fallback == (r.cut < 0)
    return locks


def contrast(w, mode):
    names = ['asof','wind_matched','station_three']
    subset = w[w.model.isin(names) & w.case.isin(MAIN)].copy()
    # Reuse the two-reference routine, restoring the comparator name before export.
    subset['model'] = subset.model.replace({'wind_matched':'guard'})
    for r in paired(subset):
        if r['model'] == 'station_three':
            if r['reference'] == 'guard':
                r['reference'] = 'wind_matched'
            yield dict(mode=mode, **r)


def disable(fold,cut):
    b = fold.locks[(fold.locks.rule == fold.rule) & (fold.locks.model == 'base')].threshold.item()
    base = fold.f['ok'] & (fold.p['asof']['base'] >= b)
    yield 'asof',base
    for name,arm in [('wind_matched','wind'), ('station_three','station')]:
        obj = fold.arms[arm]
        proposed = base.copy()
        if cut >= 0:
            checks = [p['base'] >= b for p in obj['p']]
            robust = combine(base[fold.use], *checks)
            proposed[fold.use] = robust & (obj['level'] > -50) & (obj['score'] >= cut)
        yield name,proposed


def run(cache,source,work,out):
    locks = verify(out)
    print('All locks independently verified', flush=True)
    full = pd.read_csv(out/'warnings.csv')
    rows = []
    for case in MAIN:
        for year in YEARS:
            fold = Replay(cache,source,work,case,year)
            for rule in RULES:
                fold.set_rule(rule)
                cut = locks[(locks.case == case) & (locks.year == year) & (locks.rule == rule)
                            & (locks.arm == 'station') & (locks.model == 'three')].cut.item()
                for name,mask in disable(fold,cut):
                    counts, _, _ = evaluate(fold,name,mask)
                    original = fold.raw['asof'] if name == 'asof' else fold.policy(
                        'wind' if name == 'wind_matched' else 'station','three',cut,cut < 0)
                    assert not (mask & ~original).any()
                    rows.append(dict(case=case, year=year, rule=rule, model=name,
                                     removed=int((original & ~mask).sum()), **counts))
    off = pd.DataFrame(rows)
    save(off,out/'no_addon.csv')
    save([*contrast(full,'original'), *contrast(off,'no_addon')],out/'matched.csv')
    print('Checked', len(rows),'no-add-on replays')


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
