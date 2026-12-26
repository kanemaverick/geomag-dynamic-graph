"""Descriptive audit of individual warning losses. No changes to the lock."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from policy_bands import Replay, save
from replay_bands import MAIN, stamp


def trace(cache,source,work,out):
    ledger = pd.read_csv(out/'events.csv')
    locks = pd.read_csv(out/'locked.csv')
    rows = []
    for case in MAIN:
        subset = ledger[(ledger.case == case) & (ledger.model == 'station_three')
                        & (ledger.rule == 'cool3') & (ledger.lead_h < ledger.asof_h)]
        for year,g in subset.groupby('year'):
            r = Replay(cache,source,work,case,year)
            r.set_rule('cool3')
            cut = locks[(locks.case == case) & (locks.arm == 'station') & (locks.year == year)
                        & (locks.rule == 'cool3') & (locks.model == 'three')].cut.item()
            assert cut >= 0
            f = r.f
            obj = r.arms['station']
            decision = r.policy('station','three',cut)
            _, lead, fa = r.evaluate(decision,'three')
            for event in g.itertuples():
                e = int(np.searchsorted(f['time'],np.datetime64(event.crossing)))
                assert lead.get(e,-1) == event.lead_h
                t = e-event.asof_h
                idx = np.flatnonzero(f['issue'] == t).item()
                j = np.flatnonzero(f['issue'][r.use] == t).item()
                assert r.raw['asof'][idx]
                band = bool(obj['band'][j])
                above = bool(obj['level'][j] > -50)
                timely = bool(obj['score'][j] >= cut)
                assert decision[idx] == (band and above and timely)
                rows.append(dict(case=case, year=year, crossing=event.crossing,
                                 before=event.asof_h, after=event.lead_h, old_issue=stamp(f,t),
                                 band_pass=band, above=above, time_pass=timely,
                                 suppressed_by_cooldown=bool(decision[idx]),
                                 late_false=any(e < a <= e+int(f['d'][idx]) for a in fa)))
    save(rows,out/'losses.csv')


if __name__ == '__main__':
    trace(*map(Path,sys.argv[1:]))
