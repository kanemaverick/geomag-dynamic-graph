"""Cross frozen conditional risk estimates by forecast stage, without refitting."""
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd

from experiment import choose, metrics
from geo_inputs import frame
from hazards import INPUTS

SURVIVAL = {'cover': 'mask', 'signal': 'state'}


def clock(cache, year):
    f = frame(joblib.load(cache / f'raw{year}.joblib'), 'dst1')
    return dict(events=f['events'], **{k: f[k][f['ok']] for k in ('issue', 'gate', 'y')})


def components(fold, n):
    h0, h1, h23 = (fold[k] for k in ('h0', 'h1', 'h23'))
    for x in (h0, h1, h23):
        assert x.shape == (n,) and np.all((0 <= x) & (x <= 1))
    survival = (1-h0) * (1-h1)
    np.testing.assert_array_equal(survival * h23, fold['pool'])
    return survival, h23


def compose(parts, view):
    return {name: parts[src][0] * parts[view][1] for name, src in SURVIVAL.items()}


def evaluate(val, test, values, year, model):
    a, b = np.split(values, [len(val['issue'])])
    assert len(b) == len(test['issue'])
    threshold, lock = choose(val, a)
    return [dict(year=year, model=model, rule=rule, val_false=lock['false'],
                 val_raw=lock['raw'], threshold=threshold, **metrics(test, b >= threshold, rule))
            for rule in ('cool3', 'merge24')]


def replay(cache, previous, out, start, stop):
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    archive = pd.read_csv(previous / f'annual_{start}.csv', float_precision='round_trip')
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for year in range(start, stop+1):
        val, test = clock(cache, year-1), clock(cache, year)
        n = len(val['issue']) + len(test['issue'])
        parts = {}
        for view in INPUTS:
            with np.load(previous / f'fold_{year}_{view}.npz', allow_pickle=False) as fold:
                parts[view] = components(fold, n)
                model = 'pool_'+view
                old = archive[(archive.year == year) & (archive.model == model)]
                actual = pd.DataFrame(evaluate(val, test, fold['pool'], year, model))
                pd.testing.assert_frame_equal(actual, old.reset_index(drop=True), check_exact=True)
        for view in INPUTS:
            file = out / f'fold_{year}_{view}.npz'
            scores = compose(parts, view)
            if not file.exists():
                tmp = file.with_suffix('.tmp.npz')
                np.savez(tmp, **scores)
                tmp.replace(file)
            with np.load(file, allow_pickle=False) as saved:
                for family, values in scores.items():
                    np.testing.assert_array_equal(values, saved[family])
                    records.extend(evaluate(val, test, values, year, family+'_'+view))
            print(year, view, len(records)//2, flush=True)
            pd.DataFrame(records).to_csv(out / f'annual_{start}.csv', index=False,
                                         lineterminator='\n')
            tmp = out / 'progress.tmp'
            tmp.write_text(json.dumps(dict(year=year, view=view, done=len(records)//2,
                                           updated=time.time())), encoding='utf-8')
            tmp.replace(out / 'progress.json')


if __name__ == '__main__':
    replay(*map(Path, sys.argv[1:4]), *map(int, sys.argv[4:6]))
