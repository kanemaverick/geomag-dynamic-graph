"""One post-replay stress test. Take the running maximum of validation floors."""
from pathlib import Path
import sys
import joblib
import pandas as pd
from cohort import PREV, YEARS, freeze, save
from fit_evolution import scores, context, backbones, overlay, extra


def run(cache, work, out):
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    table = pd.read_csv(work/'locked.csv', float_precision='round_trip')
    results = []
    for year in YEARS:
        fitted, _ = joblib.load(work/f'model{year}.joblib')
        for rule in freeze.RULES:
            history = table[(table.rule == rule) & (table.year <= year)]
            for name in ['full', 'protected']:
                cuts = history[history.model == name]
                usable = cuts[cuts.negatives > 0]
                cut = usable.threshold.max() if len(usable) else 2.
                fallback = bool(cuts.iloc[-1].fallback or len(usable) < 3)
                for y in [year-1, year]:
                    df, a = joblib.load(work/f'input{y}_0.joblib')
                    _, ref, half = backbones(cache, year, a, rule, old)
                    view = context(a, df)
                    ctx = freeze.context(view)
                    b, prev, _, start, _ = freeze.evaluate(view, ref, rule, ctx, verify=True)
                    risk, eligible = extra(name, df, scores(df, fitted), half)
                    mask = ref if fallback else overlay(ref, df, risk, eligible, cut)
                    c, leads, _, fa, _ = freeze.evaluate(view, mask, rule, ctx, verify=True)
                    if y < year:
                        fallback |= bool(fa-start or c['hits'] < b['hits']
                                         or c['early'] < b['early'] or c['raw'] > 104)
                    else:
                        before = {e for e, h in prev.items() if h >= 1}
                        after = {e for e, h in leads.items() if h >= 1}
                        results.append(dict(year=year, rule=rule, model=name, validation=len(usable),
                                            threshold=cut, fallback=fallback, **c, added=c['raw']-b['raw'],
                                            gained=len(after-before), lost=len(before-after),
                                            new_false=len(fa-start), gone_false=len(start-fa)))
    save(results, out/'conservative.csv')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
