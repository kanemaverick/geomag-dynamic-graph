"""Descriptive follow-up, fixed-hour risk discrimination and paired intervals."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from fit_evolution import MODELS, save
from diagnostics import weighted_ap


def stats(frame, tags):
    y = frame.offset > 0
    both = y.nunique() == 2
    for m in MODELS:
        p = frame[m]
        yield dict(**tags, model=m, n=len(y), positive=y.sum(),
                   ap=average_precision_score(y, p) if both else None,
                   auc=roc_auc_score(y, p) if both else None,
                   brier=brier_score_loss(y, p) if len(y) else None)


def describe(df):
    rates, scores = [], []
    for scope, table in [('2015-24', df[df.year < 2025]), *df.groupby('year')]:
        for age, part in table.groupby('age'):
            for key in ['all', 'ramp', 'contrast', 'fast']:
                for flag, block in ([('all', part)] if key == 'all' else part.groupby(key)):
                    positive = (block.offset > 0).sum()
                    rates.append(dict(scope=scope, age=age, group=key, level=flag, n=len(block),
                                      positive=positive, recovered=(block.recovery == 'recovered').sum(),
                                      next3=(block.distance > 0).sum(),
                                      early=(block.distance >= 2).sum()))
            for target, q in [('all', part), ('vs_recovered', part[
                    (part.recovery == 'recovered') | (part.offset > 0)])]:
                scores.extend(stats(q, dict(scope=scope, age=age, target=target)))
    return rates, scores


def contrast(frame, left, right, draw):
    y = (frame.offset > 0).to_numpy()
    w = np.vstack([np.ones(len(y)), draw[:, frame.year.to_numpy()-2015]])
    valid = (w[:, y].sum(1) > 0) & (w[:, ~y].sum(1) > 0)
    delta = weighted_ap(y, left.to_numpy(), w[valid])-weighted_ap(y, right.to_numpy(), w[valid])
    lo, hi = np.percentile(delta[1:], [2.5, 97.5])
    return dict(n=len(frame), positive=y.sum(), valid=len(delta)-1,
                ap_delta=delta[0], lower=lo, upper=hi)


def paired(df):
    draw = np.random.default_rng(42).multinomial(10, [.1]*10, 5000)
    main = df[df.year < 2025]
    for age, g in main.groupby('age'):
        for new, old in [('full', 'core'), ('wind', 'core'), ('full', 'wind'),
                         ('full', 'station'), ('full', 'latitude'), ('full', 'decay')]:
            yield dict(age=age, compare=new+'-'+old, **contrast(g, g[new], g[old], draw))
    last = main[main.age == 4].set_index('jump')
    first = main[main.age == 1].set_index('jump').loc[last.index]
    assert (first.offset == last.offset).all()
    for model in MODELS:
        yield dict(age=4, compare=model+'_4vs1', **contrast(last, last[model], first[model], draw))


def run(work, out):
    data = pd.read_csv(work/'episodes.csv', float_precision='round_trip')
    df = data[data.offset >= 0]
    rates, scores = describe(df)
    save(rates, out/'rates.csv')
    save(scores, out/'risk.csv')
    save(list(paired(df)), out/'intervals.csv')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
