"""Lock on the prior year. Every raw trigger is on the wall clock."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from align_data import CASES, YEARS, RULES, OLD, HERE, frame, activate
from fit_async import scores, FILLS
from dispatch_gate import decide
sys.path.insert(0, str(HERE.parent/'arrival_delay'))
from dispatch_score import Calendar

DIRECT = ('direct25', 'direct43')
GUARDED = ('guard', 'stricter', *DIRECT)
FIXED = ('wait', 'asof', *FILLS, 'veto', 'protect', 'agree')


class Fold:
    def __init__(self, cache, work, case, year, val=False):
        a = joblib.load(work/f'raw{year-int(val)}.joblib')
        self.f = f = frame(a, case)
        self.year = year
        old = joblib.load(cache/f'fit{year}.joblib')
        obj = joblib.load(work/f'{case}_{year}.joblib')
        self.p, self.errors = scores(f, obj, old)
        self.calendar = Calendar(dict(f, ix=f['k']), 0)
        locks = pd.read_csv(OLD, float_precision='round_trip')
        self.locks = locks[locks.year == year]

    def set_rule(self, rule):
        self.rule = rule
        old = self.locks[self.locks.rule == rule].set_index('model')
        base, gate = old.loc['base', 'threshold'], old.loc['ungated']
        f = self.f
        raw = {}
        for name in ('wait', 'asof', *FILLS):
            before = name == 'wait'
            g = f['wait_gate' if before else 'gate']
            eligible = f['common' if before else 'ok']
            raw[name] = eligible & activate(dict(g=g), self.p[name], base, 'ungated',
                                            gate.threshold, gate.fallback)
        for policy in ('veto', 'protect', 'agree'):
            raw[policy] = decide(raw['asof'], raw['ridge'], f['d'], self.p['risk'], policy)
        self.raw = raw

    def mask(self, name, threshold=2., fallback=False):
        if fallback:
            return self.raw['asof'].copy()
        if name in DIRECT:
            return self.f['ok'] & (self.p[name] >= threshold)
        return self.raw['veto' if name in GUARDED else name]

    def evaluate(self, mask, name, verify=False):
        f = self.f
        counts, lead, fa = self.calendar.score(mask, self.rule)
        stale = f['wait_stale' if name == 'wait' else 'stale']
        counts['stale'] = int((mask & stale).sum())
        counts['during_gap'] = int((mask & (f['lag'] > 0)).sum())
        if verify:
            from check_alarm import check
            actual = f['issue'][mask].tolist()
            alt = check(f['events'].tolist(), actual, self.rule)
            bad = set(actual)-self.calendar.window
            assert (lead, fa, bad) == alt
            assert set(f['issue'][mask & stale]) <= bad
        return counts, lead, fa


def within(c, b):
    return (c['early'] >= b['early'] and c['hits'] >= b['hits']
            and c['false'] <= b['false'] and c['raw_bad'] <= b['raw_bad'] and c['raw'] <= 104)


def choose(fold, rule):
    fold.set_rule(rule)
    b, _, original = fold.evaluate(fold.mask('asof'), 'asof')
    for name in GUARDED:
        threshold = 2.
        if name in DIRECT:
            ranked = np.unique(fold.p[name][fold.f['ok']])[::-1][:104]
            best = None
            for cut in np.r_[2., ranked]:
                mask = fold.mask(name, cut)
                if mask.sum() > 104:
                    break
                m, _, _ = fold.evaluate(mask, name)
                rank = (m['early'], m['hits'], -m['false'], -m['raw'], cut)
                if within(m, b) and (best is None or rank > best):
                    best = rank
            if best is not None:
                threshold = best[-1]
        trial, _, fa = fold.evaluate(fold.mask(name, threshold), name)
        fallback = not within(trial, b) or (name == 'stricter' and bool(fa-original))
        yield dict(year=fold.year, rule=rule, model=name, threshold=threshold, fallback=fallback,
                   trial_new_false=len(fa-original), trial_early=trial['early']-b['early'],
                   trial_hits=trial['hits']-b['hits'], budget=b['false'], empty_budget=b['raw_bad'],
                   **(b if fallback else trial))


def lock(cache, work):
    rows = []
    for case in CASES:
        for year in YEARS:
            fold = Fold(cache, work, case, year, True)
            for rule in RULES:
                rows.extend(dict(case=case, **row) for row in choose(fold, rule))
        print('Locked', case, flush=True)
    with (work/'locked.csv').open('x', newline='') as fp:
        pd.DataFrame(rows).to_csv(fp, index=False, lineterminator='\n')


if __name__ == '__main__':
    lock(*map(Path, sys.argv[1:]))
