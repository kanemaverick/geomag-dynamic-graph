"""Six-hour shape features and time-order controls for the frozen binary model."""
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from dual import fit_gate, SEEDS
from experiment import choose, metrics
from geo_inputs import pack, scales, station_delta, spatial, scramble

VIEWS = ('base', 'mask', 'space', 'shuffle', 'order')


def shape(x, valid):
    assert x.shape == valid.shape and x.shape[1] == 6
    diff = np.where(valid[:, :-1] & valid[:, 1:], x[:, :-1]-x[:, 1:], 0.)
    up = np.maximum(diff, 0)
    down = np.maximum(-diff, 0)
    fall = np.zeros_like(up[:, 0])
    rebound = fall.copy()
    for i in range(4):
        pair = np.minimum(up[:, i+1:].max(axis=1), down[:, i])
        fall = np.maximum(fall, pair)
        if i:
            rebound = np.maximum(rebound, np.minimum(pair, up[:, :i].max(axis=1)))
    return np.stack((x[:, 0], fall, rebound), axis=1)


def projection(values, sizes, k, year, permute=False):
    a = scales(values, k)
    t = k[:, None] - np.arange(6)
    if permute:
        rng = np.random.default_rng(31415+year)
        for row in t:
            rng.shuffle(row[1:3])
            rng.shuffle(row[3:6])
    count = np.rint(values[:, :3]*sizes)
    valid = np.repeat(count >= 2, 6, axis=1)
    a[:, :, 3:] = shape(values[t, 3:], valid[t])
    return a


def blocks(qc, cache, stop):
    with np.load(qc, allow_pickle=False) as z:
        lat, lon, stamp, field, dst = (z[key] for key in ('mlat', 'lon', 'time', 'B', 'dst'))
    sizes = np.bincount(np.digitize(abs(lat), [40, 60]), minlength=3)
    for year in range(2012, stop+1):
        a = joblib.load(cache / f'raw{year}.joblib')
        sel = (stamp >= np.datetime64(str(year))) & (stamp < np.datetime64(str(year+1)))
        np.testing.assert_array_equal(stamp[sel], a['time'])
        np.testing.assert_array_equal(dst[sel], a['dst'])
        assert np.all(np.diff(a['time']) == np.timedelta64(1, 'h'))
        delta = station_delta(field[sel])
        f = pack(a, delta, lat, lon, year)
        k = f['issue'] - 1
        real = spatial(delta, lat, lon, a['time'])
        shuffled = spatial(scramble(delta, 42+year), lat, lon, a['time'])
        views = f['views']
        for view in ('space', 'shuffle', 'order'):
            values = shuffled if view == 'shuffle' else real
            projected = projection(values, sizes, k, year, view == 'order')
            old = views['mask'][:, 25:].reshape(-1, 3, 21)
            np.testing.assert_array_equal(projected[:, :, :3].astype('float32'), old[:, :, :3])
            views[view] = np.column_stack((views['base'][:, :25],
                                           projected.reshape(len(k), -1))).astype('float32')
            assert np.isfinite(views[view]).all()
        yield f


def fold_arrays(history, val, test, view):
    assert history[-1]['year'] + 1 == val['year'] == test['year'] - 1
    x = np.concatenate([a['views'][view] for a in history])
    labels = np.concatenate([a['y'] for a in history])
    y = (labels >= 0).astype('float32')
    w = np.array([1., 6., 12., 12.], dtype='float32')[labels+1]
    w /= w.mean()
    scale = StandardScaler().fit(x)
    x = scale.transform(x).clip(-8, 8)
    both = np.vstack((val['views'][view], test['views'][view]))
    z = scale.transform(both).clip(-8, 8)
    return x, y, w, z


def fit(history, val, test, view, seeds=SEEDS, factory=None):
    x, y, w, z = fold_arrays(history, val, test, view)
    options = {} if factory is None else dict(factory=factory)
    return np.mean([fit_gate(x, y, w, z, seed, **options) for seed in seeds], axis=0)


def train(qc, cache, previous, out, start, stop):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    records, data = [], []
    for test in blocks(qc, cache, stop):
        year = test['year']
        if year >= start:
            val = data[-1]
            for view in VIEWS:
                file = out / f'fold_{year}_{view}.npz'
                ref = 'space' if view == 'order' else view
                with np.load(previous / f'fold_{year}_{ref}.npz', allow_pickle=False) as old:
                    gate = old['gate']
                if file.exists():
                    with np.load(file, allow_pickle=False) as z:
                        np.testing.assert_array_equal(gate, z['gate'])
                        pulse = z['pulse']
                else:
                    pulse = gate if view in ('base', 'mask') else fit(data[:-1], val, test, view)
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, gate=gate, pulse=pulse)
                    tmp.replace(file)
                for name, scores in [('gate', gate), ('pulse', pulse)]:
                    a, b = np.split(scores, [len(val['y'])])
                    threshold, row = choose(val, a)
                    assert len(b) == len(test['issue']) and np.isfinite(b).all()
                    for rule in ('cool3', 'merge24'):
                        records.append(dict(year=year, model=name+'_'+view, rule=rule,
                                            val_false=row['false'], val_raw=row['raw'],
                                            threshold=threshold, **metrics(test, b >= threshold, rule)))
                print(year, view, len(records)//2, flush=True)
                pd.DataFrame(records).to_csv(out / f'annual_{start}.csv', index=False,
                                             lineterminator='\n')
                tmp = out / 'progress.tmp'
                tmp.write_text(json.dumps(dict(year=year, view=view, done=len(records)//2,
                                               updated=time.time())), encoding='utf-8')
                tmp.replace(out / 'progress.json')
        data.append(test)


if __name__ == '__main__':
    qc, cache, previous, out = map(Path, sys.argv[1:5])
    start, stop = map(int, sys.argv[5:7])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    train(qc, cache, previous, out, start, stop)
