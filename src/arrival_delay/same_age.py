"""Descriptive timing contrast with equal station age and calendar boundaries."""
from pathlib import Path
import sys
import pandas as pd
from arrival_data import YEARS, save
from lock_arrival import Fold, RULES


def rows(cache, clock, batch, work):
    locks = pd.read_csv(work/'locked.csv', float_precision='round_trip')
    for year in YEARS:
        for case in ('station1', 'chain1'):
            f = Fold(cache, clock, batch, work, case, year)
            # Same possible issue hours. Availability-dependent Dst eligibility still differs.
            keep = f.a['issue'] >= 61
            assert f.a['issue'][-1] <= len(f.a['time'])-3
            for rule in RULES:
                f.baseline(rule)
                pick = locks[(locks.year == year) & (locks.case == case)
                             & (locks.rule == rule) & (locks.model == 'jump26')].iloc[0]
                for name in ('previous', 'jump26'):
                    mask = f.mask(name, pick.threshold, pick.fallback)
                    if name == 'jump26':
                        assert not (mask & ~f.ref).any()
                    c, _, _ = f.cal.score(mask & keep, rule, True)
                    yield dict(year=year, case=case, rule=rule, model=name,
                               excluded=int((mask & ~keep).sum()),
                               **{k: c[k] for k in ('early', 'hits', 'false', 'raw_bad', 'stale')})


if __name__ == '__main__':
    cache, clock, batch, work, out = map(Path, sys.argv[1:])
    save(list(rows(cache, clock, batch, work)), out/'same_age.csv')
