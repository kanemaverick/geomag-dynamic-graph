"""Lock on the prior year under the same arrival mask and issue clock."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from arrival_data import (ALL, JUMP, PREV, BATCH, YEARS, SCENARIOS, activate, apply,
                          frame, predict, predict_all, predict_four, save)
from dispatch_score import Calendar, RULES

GRID = ('retune', 'wind', 'joint', 'bridge', 'blend', 'replace')
CANDIDATES = (*GRID, 'strict', *JUMP, 'jump_add')


class Fold:
    def __init__(self, cache, clock, batch, work, case, year, val=False, actual=None):
        s, d = SCENARIOS[actual or case]
        src = year-int(val)
        df, a, x, jx = frame(work, src, s, d)
        self.cal = Calendar(a, d)
        self.df, self.a, self.year = df, a, year
        four = predict_four(a, joblib.load(cache/f'fit{year}.joblib'))
        self.four = four
        models = joblib.load(work/f'{case}_{year}.joblib')
        self.p = {k: apply(models[k], x[:, :n]) for k, n in ALL.items()}
        self.p.update({k: apply(models[k], jx[:, :n]) for k, n in JUMP.items()})
        self.p['retune'] = four['base']
        self.p['blend'] = .5*(self.p['bridge']+four['base'])
        self.p['strict'] = self.p['replace'] = self.p['bridge']
        self.p['jump_add'] = self.p['jump26']
        self.old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
        if not val:
            old = predict(df, joblib.load(clock/f'fit{year}.joblib'))
            pre = np.load(batch/f'new{year}_{s}.npy')[:len(df)]
            stacked = np.c_[jx[:, :16], pre]
            self.seven = predict_all(joblib.load(batch/f'batch{year}.joblib'), stacked, old)['pool']
            self.decisions = pd.read_csv(BATCH/'tables'/'locked.csv')

    def baseline(self, rule):
        locked = self.old
        sub = locked[(locked.year == self.year) & (locked.rule == rule)].set_index('model')
        b = sub.loc['base', 'threshold']
        u = sub.loc['ungated']
        self.base = self.four['base'] >= b
        self.ref = activate(self.a, self.four, b, 'ungated', u.threshold, u.fallback)
        self.rule = rule
        return self.cal.score(self.ref, rule, True)

    def mask(self, name, cut=0., fallback=False):
        if fallback or name == 'previous':
            return self.ref.copy()
        if name == 'seventh':
            tab = self.decisions
            row = tab[(tab.year == self.year) & (tab.rule == self.rule) & (tab.model == 'low_normal')]
            if row.fallback.item():
                return self.ref.copy()
            p = self.seven[:, 1]
        else:
            p = self.p[name]
        if name in GRID or name == 'strict':
            active = p >= cut
            if name == 'replace':
                return np.where(self.a['gate'], active, self.ref)
            return active
        mask = self.ref.copy()
        ix = self.df.row.to_numpy()
        mask[ix] &= (~self.base[ix] | (p >= .20))
        if name == 'jump_add':
            mask[ix] |= p >= cut
        return mask


def budget(m, b):
    return m['false'] <= b['false'] and m['raw_bad'] <= b['raw_bad'] and m['raw'] <= 104


def validate(fold, year, case, rule):
    baseline, _, start = fold.baseline(rule)
    for name in CANDIDATES:
        best = None
        if name == 'strict':
            cut = bridge_cut
            best = not bridge_reverted
        elif name in GRID:
            p = fold.p[name]
            positive = fold.a['gate'] if name == 'replace' else np.ones(len(p), bool)
            room = max(0, 104-int((fold.ref & ~positive).sum()))
            ranked = np.unique(p[positive])[::-1][:room]
            for value in np.r_[2., ranked]:
                mask = fold.mask(name, value)
                if mask.sum() > 104:
                    break
                c = fold.cal.score(mask, rule)[0]
                if budget(c, baseline):
                    rank = (c['early'], c['hits'], -c['false'], -c['raw'], value)
                    if best is None or rank > best:
                        best = rank
            cut = best[-1] if best is not None else 2.
        else:
            best, cut = True, .20
            if name == 'jump_add':
                # 'near' is the original zero-delay label. Rebuild on the validation clock.
                bad = ~np.isin(fold.a['issue'][fold.df.row], list(fold.cal.window))
                neg = fold.p[name][bad]
                cut = max(.5, np.nextafter(neg.max(), np.inf)) if len(neg) else 2.
        trial, _, fa = fold.cal.score(fold.mask(name, cut), rule, True)
        fallback = (not best or not budget(trial, baseline) or trial['early'] < baseline['early']
                    or trial['hits'] < baseline['hits'] or (name == 'strict' and bool(fa-start)))
        if name == 'bridge':
            bridge_cut, bridge_reverted = cut, fallback
        yield dict(year=year, case=case, rule=rule, model=name, threshold=cut, fallback=fallback,
                   budget=baseline['false'], empty_budget=baseline['raw_bad'],
                   trial_new_false=len(fa-start), trial_early=trial['early']-baseline['early'],
                   trial_hits=trial['hits']-baseline['hits'], **(baseline if fallback else trial))


def lock(cache, clock, batch, work):
    rows = []
    for case in SCENARIOS:
        for year in YEARS:
            f = Fold(cache, clock, batch, work, case, year, val=True)
            for rule in RULES:
                rows.extend(validate(f, year, case, rule))
        print('Validated', case, flush=True)
    with (work/'locked.csv').open('x', newline='') as fp:
        pd.DataFrame(rows).to_csv(fp, index=False, lineterminator='\n')


if __name__ == '__main__':
    lock(*map(Path, sys.argv[1:]))
