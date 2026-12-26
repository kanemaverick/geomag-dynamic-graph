"""Reconstruct validation locks and event pairs independently from local predictions."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / 'hour_delay'))
from one_hour import annual, evaluate

RULES = ('cool3', 'merge24')
VIEWS = ('base', 'mask', 'legacy', 'space', 'shuffle')


def clock(a):
    d = a['dst']
    starts = [i for i in np.flatnonzero(d <= -50) if i >= 24 and min(d[i-24:i]) > -50]
    issue = [i+1 for i in range(60, len(d)-3) if min(d[i-24:i]) > -50]
    assert np.array_equal(starts, a['events'])
    return np.asarray(issue), starts


def score(raw, events, rule):
    chains = []
    for t in raw:
        if not chains or (t-chains[-1][-1] >= (3 if rule == 'cool3' else 25)):
            chains.append([t])
        elif rule == 'merge24':
            chains[-1].append(t)
    leads, false = {}, set()
    for chain in chains:
        possible = [(e, t) for t in chain for e in events if 0 <= e-t <= 2 and e not in leads]
        if possible:
            e, t = min(possible)
            leads[e] = e-t
        else:
            false.add(chain[0])
    return leads, false


def select(issue, events, scores):
    best = (0, 0, 0, 0, 2.)
    order = np.argsort(-scores, kind='stable')
    for count, idx in enumerate(order[:104], 1):
        if count < len(order) and scores[order[count]] == scores[idx]:
            continue
        lead, fa = score(sorted(issue[order[:count]]), events, 'cool3')
        if len(fa) <= 10:
            best = max(best, (sum(v > 0 for v in lead.values()), len(lead), -len(fa),
                              -count, float(scores[idx])))
    return best



def mechanisms(raw, out, years):
    from sklearn.metrics import average_precision_score
    rows = []
    for year in years:
        a = joblib.load(raw / f'raw{year}.joblib')
        issue, events = clock(a)
        early = np.isin(issue+1, events) | np.isin(issue+2, events)
        actual = np.diff(np.asarray(a['dst'], dtype=float))[issue-2]
        n = len(issue)
        valid = np.isfinite(actual)
        assert early.any() and valid.any() and (valid & early).any()
        for view in VIEWS:
            with np.load(out / f'fold_{year}_{view}.npz', allow_pickle=False) as z:
                gate, aux, estimate = (z[k][-n:] for k in ('gate', 'aux', 'estimate'))
            abs_err = abs(actual-estimate)
            for name, mask in [('all', valid), ('early', valid & early)]:
                rows.append(dict(year=year, view=view, subset=name, n=int(mask.sum()),
                                 absolute_sum=abs_err[mask].sum(),
                                 persistent_sum=abs(actual[mask]).sum(),
                                 mae=abs_err[mask].mean(), persistent_mae=abs(actual[mask]).mean(),
                                 hours=n, early_hours=int(early.sum()),
                                 gate_ap=average_precision_score(early, gate),
                                 aux_ap=average_precision_score(early, aux)))
    return pd.DataFrame(rows)


def interactions(summary, draws):
    rows = []
    for rule in RULES:
        for metric in ('early', 'hits', 'false'):
            w = summary[summary.rule == rule].pivot(index='year', columns='model', values=metric)
            delta = lambda view: w['aux_'+view] - w['gate_'+view]
            for ref in ('base', 'mask', 'shuffle'):
                d = (delta('space') - delta(ref)).to_numpy()
                lo, hi = np.percentile(d[draws].sum(1), [2.5, 97.5])
                rows.append(dict(rule=rule, metric=metric, reference=ref, total=d.sum(),
                                 low=lo, high=hi, min_leave=d.sum()-d.max(), max_leave=d.sum()-d.min()))
    return pd.DataFrame(rows)


def review(paths, out, phase=False, aux=False, pulse=False):
    assert sum((phase, aux, pulse)) <= 1
    views = ('base', 'mask', 'signal', 'residual', 'relocated') if phase else VIEWS
    families = ('binary', 'phase') if phase else ('linear', 'gate')
    primary_name = 'phase_residual' if phase else 'gate_space'
    comparisons = (('J', 'binary_residual', 'phase_base', 'phase_mask', 'phase_relocated',
                    'phase_signal') if phase else
                   ('J', 'linear_space', 'gate_base', 'gate_mask', 'gate_shuffle'))
    if aux:
        families = ('gate', 'aux')
        primary_name = 'aux_space'
        comparisons = ('J', 'gate_space', 'aux_base', 'aux_mask', 'aux_shuffle')
    if pulse:
        views = ('base', 'mask', 'space', 'shuffle', 'order')
        families = ('gate', 'pulse')
        primary_name = 'pulse_space'
        comparisons = ('J', 'gate_space', 'pulse_base', 'pulse_mask', 'pulse_shuffle', 'pulse_order')
    tab = pd.concat([pd.read_csv(out / f'annual_{year}.csv', float_precision='round_trip')
                     for year in (2015, 2022)], ignore_index=True)
    records = tab.set_index(['year', 'rule', 'model'])
    assert len(records) == 200 and records.index.is_unique
    changes, diffs, summary = [], [], []
    for fold, inputs, refs in annual(paths, range(2015, 2025), RULES):
        y, rule = fold.year, fold.rule
        val = clock(joblib.load(paths[1] / f'raw{y-1}.joblib'))
        issue, events = clock(joblib.load(paths[1] / f'raw{y}.joblib'))
        np.testing.assert_array_equal(issue, fold.f['issue'][fold.f['ok']])
        stamp = lambda h: str(fold.f['time'][h].astype('datetime64[h]'))
        by = {'A': refs[0][1:], 'J': refs[1][1:]}
        for view in views:
            for family in families:
                name = family+'_'+view
                row = records.loc[y, rule, name]
                if phase:
                    values = np.load(out / f'{family}_{y}_{view}.npy', allow_pickle=False)
                else:
                    with np.load(out / f'fold_{y}_{view}.npz', allow_pickle=False) as z:
                        values = z[family]
                val_scores, scores = np.split(values, [len(val[0])])
                lock = select(*val, val_scores)
                assert lock[-1] == row.threshold and -lock[2] == row.val_false and -lock[3] == row.val_raw
                raw = issue[scores >= row.threshold]
                active = np.isin(fold.f['issue'], raw)
                c, lead, fa = evaluate(fold, 'proposal', active)
                check, false = score(raw, events, rule)
                assert check == lead and false == fa
                for k in ('n', 'raw', 'raw_bad', 'hits', 'early', 'two', 'false',
                          'g_false', 'other_false', 'blocked'):
                    assert c[k] == row[k], (y, name, rule, k, c[k], row[k])
                by[name] = lead, fa
        for e in events:
            times = {key: pair[0].get(e, -1) for key, pair in by.items()}
            if len(set(times.values())) > 1:
                changes.append(dict(year=y, rule=rule, crossing=stamp(e), **times))
        primary, base = by[primary_name], by['J']
        for t in sorted(primary[1] ^ base[1]):
            diffs.append(dict(year=y, rule=rule, issue=stamp(t),
                              **{primary_name: int(t in primary[1]), 'J': int(t in base[1])}))
        for name, pair in by.items():
            early = {e for e, h in pair[0].items() if h > 0}
            prev = {e for e, h in base[0].items() if h > 0}
            summary.append(dict(year=y, rule=rule, model=name, early=len(early), hits=len(pair[0]),
                                false=len(pair[1]), gained=len(early-prev), lost=len(prev-early),
                                new_false=len(pair[1]-base[1]), gone_false=len(base[1]-pair[1])))
    summary = pd.DataFrame(summary)
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    uncertainty = []
    for rule in RULES:
        for metric in ('early', 'hits', 'false'):
            w = summary[summary.rule == rule].pivot(index='year', columns='model', values=metric)
            for ref in comparisons:
                v = (w[primary_name]-w[ref]).to_numpy()
                lo, hi = np.percentile(v[draws].sum(1), [2.5, 97.5])
                uncertainty.append(dict(rule=rule, metric=metric, reference=ref, total=v.sum(),
                                        low=lo, high=hi, min_leave=v.sum()-v.max(), max_leave=v.sum()-v.min()))
    if aux:
        mechanisms(paths[1], out, range(2015, 2025)).to_csv(
            out / 'mechanisms.csv', index=False, lineterminator='\n')
        interactions(summary, draws).to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    for name, rows in [('annual', tab), ('changes', changes), ('false_changes', diffs),
                       ('paired', summary), ('uncertainty', uncertainty)]:
        pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False, lineterminator='\n')


if __name__ == '__main__':
    cache, source, work, out = map(Path, sys.argv[1:5])
    review((cache, source, work), out, phase='--phase' in sys.argv[5:], aux='--aux' in sys.argv[5:],
           pulse='--pulse' in sys.argv[5:])
