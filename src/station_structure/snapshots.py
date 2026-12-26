"""Evaluate three fixed summaries from one eight-epoch trajectory per seed."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from common_field import blocks, NEW_SEEDS
from dual import fit_gate, SEEDS
from experiment import choose, metrics
from pulse import fold_arrays

VIEWS = ('real_weight', 'real_last', 'perm_weight', 'perm_last', 'real_prob')


def average(models):
    result = deepcopy(models[-1])
    with torch.no_grad():
        for dest, *params in zip(result.parameters(), *(m.parameters() for m in models), strict=True):
            dest.copy_(torch.stack(params).mean(0))
    return result


def trajectory(arrays, seed, probability):
    snapshots = []

    def capture(epoch, model):
        if epoch >= 5:
            snapshots.append(deepcopy(model).eval())

    last = fit_gate(*arrays, seed, capture=capture)
    assert len(snapshots) == 4
    x = torch.from_numpy(arrays[-1])
    with torch.no_grad():
        def score(model):
            return torch.sigmoid(model(x)).numpy()

        np.testing.assert_array_equal(last, score(snapshots[-1]))
        result = dict(last=last, weight=score(average(snapshots)))
        if probability:
            result['prob'] = np.mean([score(m) for m in snapshots], axis=0)
    return result


def evaluate_fold(data, val, test, source, out, location):
    year = test['year']
    key = location + '_rotate'
    arrays = fold_arrays(data, val, test, key)
    with np.load(source / f'fold_{year}_{key}.npz', allow_pickle=False) as baseline:
        for group, seeds in [('old', SEEDS), ('new', NEW_SEEDS)]:
            # One atomic file per three-seed group keeps all views together on resume.
            file = out / f'group_{year}_{location}_{group}.npz'
            if not file.exists():
                runs = [trajectory(arrays, seed, location == 'real') for seed in seeds]
                predictions = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
                np.testing.assert_array_equal(predictions['last'], baseline[group])
                predictions['last'] = baseline[group]
                tmp = file.with_suffix('.tmp.npz')
                np.savez(tmp, **predictions)
                tmp.replace(file)
            with np.load(file, allow_pickle=False) as z:
                np.testing.assert_array_equal(z['last'], baseline[group])
                yield group, {location+'_'+k: z[k] for k in z.files}


def train(qc, cache, source, out, start, stop):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    records, data = [], []
    for test in blocks(qc, cache, stop, basis=True):
        year = test['year']
        if year >= start:
            val = data[-1]
            for loc in ('real', 'perm'):
                pairs = dict(evaluate_fold(data[:-1], val, test, source, out, loc))
                for view in VIEWS:
                    if not view.startswith(loc+'_'):
                        continue
                    file = out / f'fold_{year}_{view}.npz'
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, **{name: p[view] for name, p in pairs.items()})
                    tmp.replace(file)
                    for group, scores in pairs.items():
                        a, b = np.split(scores[view], [len(val['y'])])
                        assert len(b) == len(test['issue']) and np.isfinite(scores[view]).all()
                        threshold, row = choose(val, a)
                        for rule in ('cool3', 'merge24'):
                            records.append(dict(year=year, model=group+'_'+view, rule=rule,
                                                val_false=row['false'], val_raw=row['raw'],
                                                threshold=threshold, **metrics(test, b >= threshold, rule)))
                print(year, loc, len(records)//2, flush=True)
                pd.DataFrame(records).to_csv(out / f'annual_{start}.csv', index=False,
                                             lineterminator='\n')
                tmp = out / 'progress.tmp'
                tmp.write_text(json.dumps(dict(year=year, view=loc, done=len(records)//2,
                                               updated=time.time())), encoding='utf-8')
                tmp.replace(out / 'progress.json')
        data.append(test)


if __name__ == '__main__':
    qc, cache, source, out = map(Path, sys.argv[1:5])
    start, stop = map(int, sys.argv[5:7])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    train(qc, cache, source, out, start, stop)
