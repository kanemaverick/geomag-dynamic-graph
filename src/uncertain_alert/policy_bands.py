"""Issue-clock policies. Current outcomes appear only in evaluation."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from fit_bands import (PRIOR, CASES, ARMS, YEARS, RULES, estimates, eligible, predict, signals,
                       probability, activate, save)
from lock_async import Fold
from residual_band import bands
from rolling_cap import select

GRID = (0., .1, .2, .35, .50, .65, .80)
SPANS = {'one': (1,0), 'three': (3,0), 'reserve': (3,1)}
FIXED = ('point','band','timed','fixed','filter','stale_only','phase_only')
DIFF = ('early','hits','false','raw_bad','g_false','other_false')


def rescore(f, old, target, use):
    # The centre is clipped before band construction. Keep band endpoints intact.
    age = f['d'][use]
    history = f['history'][use]
    step = age[:, None]-np.arange(24)
    past = np.take_along_axis(history, np.maximum(-step, 0), axis=1)
    fill = past+np.maximum(step, 0)*((target-history[:, 0])/age)[:, None]
    wind = {key: value[use] for key, value in f['wind'].items()}
    x = f['x'][use].copy()
    x[:, :25] = signals.sw_linear.features(dict(wind, dst=fill))
    return predict(dict(x=x), old)


def combine(base, centre, lower, upper):
    same = (centre == lower) & (centre == upper)
    return np.where(same, centre, base)


class Replay(Fold):
    def __init__(self, cache, source, work, case, year, val=False):
        super().__init__(cache, source, case, year, val)
        self.case = case
        old = joblib.load(cache/f'fit{year}.joblib')
        f = self.f
        self.use = use = eligible(f)
        self.arms = {}
        for arm in ARMS:
            obj = joblib.load(work/f'{case}_{year}_{arm}.joblib')
            level, z = estimates(f, obj['model'], arm)
            lo, hi, n = bands(*obj['calibration'], f['d'][use], level)
            score = probability(obj['phase'], z)
            p = [rescore(f, old, v, use) for v in (level, lo, hi)]
            if arm == 'station':
                for key in ('base','ungated'):
                    np.testing.assert_allclose(p[0][key], self.p['ridge'][key][use], atol=1e-10, rtol=0.)
            self.arms[arm] = dict(level=level, lo=lo, hi=hi, n=n, score=score, p=p)

    def set_rule(self, rule):
        super().set_rule(rule)
        old = self.locks[self.locks.rule == rule].set_index('model')
        base, gate = old.loc['base','threshold'], old.loc['ungated']
        for arm, obj in self.arms.items():
            raw = [activate(dict(g=self.f['gate'][self.use]), p, base, 'ungated',
                            gate.threshold, gate.fallback) for p in obj['p']]
            obj['point'] = raw[0]
            obj['band'] = combine(self.raw['asof'][self.use], *raw)
            if arm == 'station':
                assert np.array_equal(raw[0], self.raw['ridge'][self.use])

    def policy(self, arm, name, cut=.50, fallback=False):
        result = self.raw['asof'].copy()
        if fallback:
            return result
        obj = self.arms[arm]
        if name == 'filter':
            part = result[self.use]
        else:
            part = obj['point' if name in ('point','timed') else 'band'].copy()
        if name not in ('point','band','phase_only'):
            part &= obj['level'] > -50
        if name not in ('point','band','stale_only'):
            part &= obj['score'] >= cut
        result[self.use] = part
        return result


def trials(fold, arm):
    baseline = fold.evaluate(fold.raw['asof'], 'asof')[0]
    for cut in GRID:
        m = fold.evaluate(fold.policy(arm,'three',cut), 'three')[0]
        yield dict(case=fold.case, arm=arm, year=fold.year-1, rule=fold.rule,
                   cut=cut, raw=m['raw'], **{k:m[k]-baseline[k] for k in DIFF})


def lock(cache, source, work):
    archive, locked = [], []
    for case in CASES:
        history = {(a,r): [] for a in ARMS for r in RULES}
        for year in YEARS:
            fold = Replay(cache,source,work,case,year,True)
            for rule in RULES:
                fold.set_rule(rule)
                for arm in ARMS:
                    rows = list(trials(fold,arm))
                    archive.extend(rows)
                    pool = history[arm,rule]
                    pool.extend(rows)
                    for name,(span, margin) in SPANS.items():
                        value = select(pool,span,margin)
                        locked.append(dict(case=case, year=year, rule=rule, arm=arm, model=name,
                                           first=max(2014,year-span), last=year-1,
                                           cut=-1. if value is None else value, fallback=value is None))
        print('Validated',case,flush=True)
    save(archive,work/'validation.csv')
    with (work/'locked.csv').open('x', newline='') as fp:
        pd.DataFrame(locked).to_csv(fp,index=False,lineterminator='\n')


if __name__ == '__main__':
    lock(*map(Path,sys.argv[1:]))
