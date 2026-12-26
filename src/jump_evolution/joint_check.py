"""Descriptive post-hoc intersection. Keep all four ages and censored alerts."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from cohort import PREV, YEARS, freeze, save
from fit_evolution import backbones, context


def run(cache, work, extra, out):
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    records = pd.read_csv(work/'episodes.csv')
    rows, events = [], []
    for year in YEARS:
        df, a = joblib.load(work/f'input{year}_0.joblib')
        groups = records[records.year == year]
        assert groups.jump.tolist() == df.jump.tolist()
        both = (groups.ramp == 'yes') & (groups.fast == 'yes')
        view = context(a, df)
        ctx = freeze.context(view)
        for age in range(1, 5):
            yes = groups[both & (groups.age == age)]
            complete = yes[yes.offset >= 0]
            trigger = df.row[(both & (groups.age == age)).to_numpy()]
            assert len(trigger) == len(yes)
            for rule in freeze.RULES:
                _, ref, _ = backbones(cache, year, a, rule, old)
                mask = ref.copy()
                mask[trigger] = True
                b, prev, _, start, _ = freeze.evaluate(view, ref, rule, ctx, verify=True)
                c, leads, _, fa, _ = freeze.evaluate(view, mask, rule, ctx, verify=True)
                rows.append(dict(year=year, age=age, rule=rule, signals=len(yes),
                                 complete=len(complete), positive=(complete.offset > 0).sum(),
                                 next3=(yes.distance > 0).sum(), timely=(yes.distance >= 2).sum(),
                                 added=c['raw']-b['raw'], d_early=c['early']-b['early'],
                                 d_hits=c['hits']-b['hits'], d_false=c['false']-b['false'],
                                 d_bad=c['raw_bad']-b['raw_bad'], new_false=len(fa-start),
                                 gone_false=len(start-fa)))
        for jump, g in groups.groupby('jump'):
            flags = {}
            for r in g.itertuples():
                flags[f'age{int(r.age)}'] = ''.join(getattr(r, k)[0] for k in
                                                   ['ramp', 'contrast', 'fast'])
            events.append(dict(year=year, jump=jump, offset=g.offset.iloc[0],
                               recovery=g.recovery.iloc[0], **flags))
        if year == 2024:
            # Separate completeness check, never used in a fit or annual evaluation.
            with np.load(extra) as z:
                assert a['time'][-1]+np.timedelta64(1, 'h') == z['time'][0]
                dst = np.r_[a['dst'], z['dst'][:24]]
            for r in groups[both & (groups.offset < 0) & (groups.age == 4)].itertuples():
                j = np.searchsorted(a['time'], np.datetime64(r.jump))
                tail = dst[j+1:j+25]
                assert len(tail) == 24 and np.isfinite(tail).all()
                print(r.jump, 'cross-year offset', next((k for k, x in enumerate(tail, 1)
                                                         if x <= -50), 0))
    save(rows, out/'joint_check.csv')
    save(events, out/'events_flags.csv')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
