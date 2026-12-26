"""Evaluate the locked policies. Export only aggregated or event-level results."""
from pathlib import Path
import sys
import hashlib

import joblib
import numpy as np
import pandas as pd
from freeze import NAMES, RULES, YEARS, context, decision, evaluate, within
from signals import pack, segment, split, predict


def monthly(a, eligible, b, m):
    """Sample calendar months jointly. False counts are per period, not rates."""
    months = a['time'].astype('datetime64[M]').astype(int)
    months -= months[0]
    n = months[-1]+1
    def hist(items):
        return np.bincount(months[list(items)], minlength=n)
    draws = np.random.default_rng(42).multinomial(n, np.ones(n)/n, size=5000)
    den = draws @ hist(eligible)
    use = den > 0
    early = draws @ (hist(m[2])-hist(b[2]))
    change = draws @ (hist(m[3])-hist(b[3]))
    lo, hi = (np.percentile(100*early[use]/den[use], [2.5, 97.5])
              if use.any() else (None, None))
    f_lo, f_hi = np.percentile(change, [2.5, 97.5])
    return dict(months=int((hist(eligible) > 0).sum()), lo_pp=lo, hi_pp=hi,
                false_lo=f_lo, false_hi=f_hi)


def assess(period, case, a, scores, val, output):
    lag = int(case == 'chain1')
    ctx = context(a, lag)
    gate, target, fixed, _ = ctx
    time = a['time']
    def stamp(t):
        return str(time[t])
    for rule in RULES:
        settings = val[val.rule == rule].set_index('model')
        base_cut = settings.loc['base', 'threshold']
        base_mask = scores['base'] >= base_cut
        key = dict(period=period, case=case, rule=rule)
        results = {}
        for name in NAMES:
            row = settings.loc[name]
            mask = decision(a, scores, name, base_cut, row)
            assert np.array_equal(mask[~a['g']], base_mask[~a['g']])
            results[name] = evaluate(a, mask, rule, ctx, lag=lag, verify=True)
            out, leads, early, false, bad = results[name]
            ref = results['base']
            gain = len(early-ref[2])
            loss = len(ref[2]-early)
            output['summary'].append(dict(**key, model=name, **out,
                                          gains=gain, losses=loss,
                                          new_false=len(false-ref[3]), gone_false=len(ref[3]-false),
                                          new_bad=len(bad-ref[4]), gone_bad=len(ref[4]-bad),
                                          passes=within(out, ref[0]) and gain > loss,
                                          **monthly(a, target, ref, results[name])))
            if case == 'normal':
                for year in np.unique(time.astype('datetime64[Y]')):
                    def event_year(t):
                        return time[t].astype('datetime64[Y]') == year
                    output['years'].append(dict(**key, model=name, year=str(year),
                        opportunities=sum(map(event_year, target)), g_early=sum(map(event_year, early)),
                        early=sum(event_year(e) and h > 0 for e, h in leads.items()),
                        hits=sum(map(event_year, leads)), false=sum(map(event_year, false)),
                        g_false=sum(map(event_year, false & gate)), raw_bad=sum(map(event_year, bad))))
        for e in sorted(a['events']):
            r = dict(**key, event=stamp(e), opportunity=int(e in target),
                     fixed=int(e in fixed), g_lead1=int(e-2-lag in gate),
                     g_lead2=int(e-3-lag in gate))
            for name, (_, leads, qualified, _, _) in results.items():
                r[name] = leads.get(e, -1)
                r[name+'_g'] = int(e in qualified)
            output['events'].append(r)
        for t in sorted(set.union(*(res[3] for res in results.values()))):
            output['false'].append(dict(**key, first_bin=stamp(t), in_gate=int(t in gate),
                                        **{k: int(t in v[3]) for k, v in results.items()}))


def run(qc, extra, work, dest):
    raw = (work/'frozen.csv').read_bytes()
    print('Reading locked thresholds', hashlib.sha256(raw).hexdigest())
    frozen = pd.read_csv(work/'frozen.csv', float_precision='round_trip')
    assert len(frozen) == len(YEARS)*len(NAMES)*len(RULES)
    assert not frozen.duplicated(['year', 'rule', 'model']).any()
    output = {k: [] for k in ('summary', 'events', 'false', 'years')}
    with np.load(work/'historic.npz') as z:
        data = dict(z)
    for year in YEARS:
        val = frozen[frozen.year == year]
        fitted = joblib.load(work/f'model{year}.joblib')
        valid = split(data, year-1, year)
        expected = predict(valid, fitted)
        for rule in RULES:
            settings = val[val.rule == rule].set_index('model')
            for name, row in settings.iterrows():
                mask = decision(valid, expected, name, settings.loc['base', 'threshold'], row)
                c = evaluate(valid, mask, rule, context(valid), verify=True)[0]
                assert all(row[k] == v for k, v in c.items())
        if year < 2023:
            test = split(data, year, year+1)
            assess(str(year), 'normal', test, predict(test, fitted), val, output)
        else:
            main = segment(qc, 2023, 2025)
            test = pack(main)
            normal = predict(test, fitted)
            late = predict(pack(main, lag=1), fitted)
            np.testing.assert_array_equal(normal['base'], late['base'])
            for case in ('normal', 'station1', 'chain1'):
                assess('main', case, test, late if case == 'station1' else normal, val, output)
            external = pack(segment(extra, 2025, 2026))
            assess('extra', 'normal', external, predict(external, fitted), val, output)
    dest.mkdir(exist_ok=True, parents=True)
    (dest/'frozen.csv').write_bytes(raw)
    for k, records in output.items():
        pd.DataFrame(records).to_csv(dest/(k+'.csv'), index=False, lineterminator='\n',
                                     float_format='%.4f')
        print(k, len(records))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
