"""Descriptive post-replay checks. No fitting or threshold changes."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from fit_batch import PREV, YEARS, save
from decisions import grid, raw_mask, emitted
from run_policies import annual
from spot import spot


def multiplicity(ledger):
    part = ledger[(ledger.rule == 'cool3') & (ledger.delay == 'on_time') & (ledger.year < 2025)]
    tab = part.pivot(index='year', columns='model', values='early')
    names = [name for name, _, _, key in grid('cool3') if key == 'pool']
    assert len(names) == 25 and len(tab) == 10
    changes = tab[names].sub(tab.previous, axis=0).to_numpy()
    signs = np.array(list(product([-1, 1], repeat=10)))
    null = signs @ changes
    best = null.max(1)
    for i, name in enumerate(names):
        actual = changes[:, i].sum()
        yield dict(model=name, gain=actual, nonzero_years=np.count_nonzero(changes[:, i]),
                   one_sided=(null[:, i] >= actual).mean(), family=(best >= actual).mean())


def verify(cache, clock, work, out):
    ledger = pd.read_csv(out/'warnings.csv')
    old = pd.read_csv(PREV/'locked.csv', float_precision='round_trip')
    locks = pd.read_csv(out/'locked.csv')
    stamps = []
    count = 0
    for year in YEARS:
        for shift in (-1, 0, 1):
            df, a, s, masks = annual(cache, clock, work, year, shift, old)
            base, ref = masks['cool3']
            p = s['pool']
            prob = dict(zip(df.row, p[:, 1]))
            ix = np.flatnonzero(ref)
            times = (a['ix'][ix]+1).tolist()
            for mode, name, watch, cooling in [('ref', 'keep_normal', 'keep', 'normal'),
                                               ('low', 'low_normal', 'low', 'normal'),
                                               ('joint', 'low_joint', 'low', 'joint')]:
                issued, boosted, held = spot(times, [prob.get(i) for i in ix],
                                             base[ix].tolist(), mode)
                mask = raw_mask(df, base, ref, p, watch)
                _, sent, up = emitted(a, df, mask, p, cooling, 0)
                assert issued == sent and boosted == up
                assert held == (a['ix'][ref & ~mask]+1).tolist()
                count += 1
                if shift != 0:
                    continue
                fallback = locks[(locks.year == year) & (locks.rule == 'cool3')
                                 & (locks.model == name)].fallback.item()
                if fallback:
                    issued, boosted, held = spot(times, [prob.get(i) for i in ix],
                                                 base[ix].tolist(), 'ref')
                row = ledger[(ledger.year == year) & (ledger.rule == 'cool3') &
                             (ledger.delay == 'on_time') & (ledger.model == name)].iloc[0]
                assert len(issued) == row.issued and len(boosted) == row.upgrades
                for event in a['events']:
                    if event-1 not in issued and event-2 not in issued:
                        continue
                    if mode == 'ref':
                        continue
                    old_sent = spot(times, [prob.get(i) for i in ix], base[ix].tolist(), 'ref')[0]
                    if any(event-t in [1, 2] for t in old_sent):
                        continue
                    when = min(t for t in issued if 1 <= event-t <= 2)
                    prior = [t for t in old_sent if 0 < when-t < 3]
                    stamps.append(dict(year=year, model=name, event=str(a['time'][event]),
                                       issued=str(a['time'][when]), upgraded=when in boosted,
                                       blocker=str(a['time'][prior[-1]]) if prior else '',
                                       held=bool(prior and prior[-1] in held)))
    print('Independent sequence checks', count)
    save(stamps, out/'rescued.csv')
    save(list(multiplicity(ledger)), out/'selection.csv')


if __name__ == '__main__':
    verify(*map(Path, sys.argv[1:]))
