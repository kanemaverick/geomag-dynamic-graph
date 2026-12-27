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


def interactions(summary, draws, pair=('aux', 'gate'), refs=('base', 'mask', 'shuffle'), target='space'):
    rows = []
    for rule in RULES:
        for metric in ('early', 'hits', 'false'):
            w = summary[summary.rule == rule].pivot(index='year', columns='model', values=metric)
            delta = lambda view: w[pair[0]+'_'+view] - w[pair[1]+'_'+view]
            for ref in refs:
                d = (delta(target) - delta(ref)).to_numpy()
                lo, hi = np.percentile(d[draws].sum(1), [2.5, 97.5])
                rows.append(dict(rule=rule, metric=metric, reference=ref, total=d.sum(),
                                 low=lo, high=hi, min_leave=d.sum()-d.max(), max_leave=d.sum()-d.min()))
    return pd.DataFrame(rows)



def common_interactions(summary, draws, cells=('full', 'common', 'contrast', 'mask'),
                        families=('real', 'perm')):
    a, b, c, e = cells
    rows = []
    for rule in RULES:
        for metric in ('early', 'hits', 'false'):
            w = summary[summary.rule == rule].pivot(index='year', columns='model', values=metric)
            for family in families:
                key = family + '_'
                d = (w[key+a] - w[key+b] - w[key+c] + w[key+e]).to_numpy()
                lo, hi = np.percentile(d[draws].sum(1), [2.5, 97.5])
                rows.append(dict(rule=rule, metric=metric, family=family, total=d.sum(),
                                 low=lo, high=hi, min_leave=d.sum()-d.max(), max_leave=d.sum()-d.min()))
    return pd.DataFrame(rows)


def review(paths, out, phase=False, aux=False, pulse=False, temporal=False, offset=False,
           vector=False, common=False, basis=False, repeat=False, split=False, snapshots=False,
           low_rank=False, excursion=False, agreement=False, coupling=False, polarity=False, compression=False, exposure=False, innovation=False,
           smoothing=False, hazards=False, stages=False, conditional=False, ranking=False):
    assert sum((phase, aux, pulse, temporal, offset, vector, common, basis, repeat, split, snapshots, low_rank, excursion, agreement, coupling, polarity, compression, exposure, innovation, smoothing, hazards, stages, conditional, ranking)) <= 1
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
    if temporal:
        views = ('base', 'mask', 'space', 'shuffle', 'order')
        families = ('mean', 'time')
        primary_name = 'time_space'
        comparisons = ('J', 'mean_space', 'time_base', 'time_mask', 'time_shuffle', 'time_order')
    if offset:
        families = ('gate', 'offset')
        primary_name = 'offset_space'
        comparisons = ('J', 'gate_space', 'offset_base', 'offset_mask', 'offset_shuffle')
    if vector:
        views = ('mask', 'length', 'turn', 'down', 'vector')
        families = ('real', 'perm')
        primary_name = 'real_vector'
        comparisons = ('J', 'real_mask', 'real_length', 'real_turn', 'real_down', 'perm_vector')
    if common:
        views = ('mask', 'common', 'contrast', 'full', 'vector')
        families = ('real', 'perm')
        primary_name = 'real_full'
        comparisons = ('J', 'real_mask', 'real_common', 'real_contrast', 'real_vector', 'perm_full')
    if basis:
        views = ('vector', 'rotate', 'shift', 'pool', 'full')
        families = ('real', 'perm')
        primary_name = 'real_rotate'
        comparisons = ('J', 'real_vector', 'perm_rotate', 'real_shift', 'real_pool', 'real_full')
    if repeat:
        views = ('real_rotate', 'real_vector', 'perm_rotate', 'perm_vector', 'real_full')
        families = ('old', 'new')
        primary_name = 'new_real_rotate'
        comparisons = ('J', 'old_real_rotate', 'new_real_vector', 'new_perm_rotate', 'new_real_full')
    if split:
        views = ('real_split', 'real_joint', 'perm_split', 'perm_joint', 'real_sham')
        families = ('old', 'new')
        primary_name = 'new_real_split'
        comparisons = ('J', 'new_real_joint', 'new_perm_split', 'new_real_sham', 'old_real_split')
    if snapshots:
        views = ('real_weight', 'real_last', 'perm_weight', 'perm_last', 'real_prob')
        families = ('old', 'new')
        primary_name = 'new_real_weight'
        comparisons = ('J', 'new_real_last', 'new_perm_weight', 'new_real_prob', 'old_real_weight')
    if low_rank:
        views = ('base', 'mask', 'common', 'real', 'perm')
        families = ('plain', 'cross')
        primary_name = 'cross_real'
        comparisons = ('J', 'plain_real', 'cross_perm', 'cross_common', 'cross_mask', 'cross_base')
    if excursion:
        views = ('mask', 'net', 'peak', 'unsigned', 'reverse')
        families = ('real', 'perm')
        primary_name = 'real_peak'
        comparisons = ('J', 'real_net', 'real_mask', 'perm_peak', 'real_unsigned', 'real_reverse')
    if agreement:
        views = ('mask', 'net', 'direction', 'extent', 'joint')
        families = ('real', 'perm')
        primary_name = 'real_joint'
        comparisons = ('J', 'real_net', 'real_mask', 'perm_joint', 'real_direction', 'real_extent')
    if coupling:
        views = ('main', 'cover', 'square', 'wind', 'coupled')
        families = ('real', 'perm')
        primary_name = 'real_coupled'
        comparisons = ('J', 'real_main', 'real_cover', 'perm_coupled', 'real_square', 'real_wind')
    if polarity:
        views = ('main', 'signed', 'up', 'down', 'absolute')
        families = ('real', 'perm')
        primary_name = 'real_up'
        comparisons = ('J', 'real_main', 'real_signed', 'perm_up', 'real_down', 'real_absolute')
    if compression:
        views = ('main', 'signed', 'availability', 'attenuated', 'joint')
        families = ('real', 'perm')
        primary_name = 'real_joint'
        comparisons = ('J', 'real_main', 'real_signed', 'perm_joint', 'real_availability', 'real_attenuated')
    if exposure:
        views = ('main', 'signed', 'recent', 'mean', 'prior')
        families = ('real', 'perm')
        primary_name = 'real_prior'
        comparisons = ('J', 'real_main', 'real_signed', 'perm_prior', 'real_recent', 'real_mean')
    if innovation:
        views = ('base', 'mask', 'raw', 'state', 'innovation')
        families = ('real', 'perm')
        primary_name = 'real_innovation'
        comparisons = ('J', 'real_base', 'real_mask', 'perm_innovation', 'real_raw', 'real_state')
    if smoothing:
        views = ('raw', 'state', 'mid', 'front', 'fixed')
        families = ('real', 'perm')
        primary_name = 'real_fixed'
        comparisons = ('J', 'real_raw', 'real_state', 'perm_fixed', 'real_mid', 'real_front')
    if hazards:
        views = ('base', 'mask', 'raw', 'perm', 'state')
        families = ('split', 'pool')
        primary_name = 'split_state'
        comparisons = ('J', 'pool_state', 'split_base', 'split_mask', 'split_raw', 'split_perm')
    if stages:
        views = ('base', 'mask', 'raw', 'perm', 'state')
        families = ('cover', 'signal')
        primary_name = 'cover_state'
        comparisons = ('J', 'signal_state', 'cover_base', 'cover_mask', 'cover_raw', 'cover_perm')
    if conditional:
        views = ('base', 'mask', 'raw', 'perm', 'state')
        families = ('product', 'window')
        primary_name = 'product_state'
        comparisons = ('J', 'window_state', 'product_base', 'product_mask', 'product_raw', 'product_perm')
    if ranking:
        views = ('base', 'mask', 'raw', 'perm', 'state')
        families = ('rank', 'window')
        primary_name = 'rank_state'
        comparisons = ('J', 'window_state', 'rank_base', 'rank_mask', 'rank_raw', 'rank_perm')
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
    if temporal:
        interactions(summary, draws, ('time', 'mean'), ('shuffle',)).to_csv(
            out / 'interactions.csv', index=False, lineterminator='\n')
    if ranking:
        interactions(summary, draws, ('rank', 'window'), ('base', 'mask', 'raw', 'perm'),
                     target='state').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if conditional:
        interactions(summary, draws, ('product', 'window'), ('base', 'mask', 'raw', 'perm'),
                     target='state').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if stages:
        interactions(summary, draws, ('cover', 'signal'), ('base', 'mask', 'raw', 'perm'),
                     target='state').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if hazards:
        interactions(summary, draws, ('split', 'pool'), ('base', 'mask', 'raw', 'perm'),
                     target='state').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if smoothing:
        interactions(summary, draws, ('real', 'perm'), ('raw', 'state', 'mid', 'front'),
                     target='fixed').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if innovation:
        interactions(summary, draws, ('real', 'perm'), ('base', 'mask', 'raw', 'state'),
                     target='innovation').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if exposure:
        interactions(summary, draws, ('real', 'perm'), ('main', 'signed', 'recent', 'mean'),
                     target='prior').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if compression:
        interactions(summary, draws, ('real', 'perm'), ('main', 'signed', 'availability', 'attenuated'),
                     target='joint').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if polarity:
        interactions(summary, draws, ('real', 'perm'), ('main', 'signed', 'down', 'absolute'),
                     target='up').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if coupling:
        interactions(summary, draws, ('real', 'perm'), ('main', 'cover', 'square', 'wind'),
                     target='coupled').to_csv(out / 'interactions.csv', index=False, lineterminator='\n')
    if agreement:
        interactions(summary, draws, ('real', 'perm'), ('net', 'direction', 'extent'), target='joint').to_csv(
            out / 'interactions.csv', index=False, lineterminator='\n')
    if excursion:
        interactions(summary, draws, ('real', 'perm'), ('net', 'reverse'), target='peak').to_csv(
            out / 'interactions.csv', index=False, lineterminator='\n')
    if low_rank:
        interactions(summary, draws, ('cross', 'plain'), ('perm', 'common'), target='real').to_csv(
            out / 'interactions.csv', index=False, lineterminator='\n')
    if repeat or split or snapshots:
        common_interactions(summary, draws, views[:4], families).to_csv(
            out / 'interactions.csv', index=False, lineterminator='\n')
    if basis:
        common_interactions(summary, draws, ('pool', 'shift', 'rotate', 'vector')).to_csv(
            out / 'interactions.csv', index=False, lineterminator='\n')
    if common:
        common_interactions(summary, draws).to_csv(
            out / 'interactions.csv', index=False, lineterminator='\n')
    for name, rows in [('annual', tab), ('changes', changes), ('false_changes', diffs),
                       ('paired', summary), ('uncertainty', uncertainty)]:
        pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False, lineterminator='\n')


if __name__ == '__main__':
    cache, source, work, out = map(Path, sys.argv[1:5])
    review((cache, source, work), out, phase='--phase' in sys.argv[5:], aux='--aux' in sys.argv[5:],
           pulse='--pulse' in sys.argv[5:], temporal='--temporal' in sys.argv[5:],
           offset='--offset' in sys.argv[5:], vector='--vector' in sys.argv[5:],
           common='--common' in sys.argv[5:], basis='--basis' in sys.argv[5:],
           repeat='--repeat' in sys.argv[5:], split='--split' in sys.argv[5:],
           snapshots='--snapshots' in sys.argv[5:], low_rank='--low-rank' in sys.argv[5:],
           excursion='--excursion' in sys.argv[5:], agreement='--agreement' in sys.argv[5:],
           coupling='--coupling' in sys.argv[5:], polarity='--polarity' in sys.argv[5:],
           compression='--compression' in sys.argv[5:], exposure='--exposure' in sys.argv[5:],
           innovation='--innovation' in sys.argv[5:], smoothing='--smoothing' in sys.argv[5:],
           hazards='--hazards' in sys.argv[5:],
           stages='--stages' in sys.argv[5:],
           conditional='--conditional' in sys.argv[5:],
           ranking='--ranking' in sys.argv[5:])
