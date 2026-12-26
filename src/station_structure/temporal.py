"""Matched end-of-window temporal filters, without access to future measurements."""
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from dual import Dual, fit_gate, SEEDS
from experiment import choose, metrics
from geo_inputs import pack, scales, station_delta, spatial, scramble

VIEWS = ('base', 'mask', 'space', 'shuffle', 'order')


class Temporal(Dual):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.station = nn.ModuleList(nn.Linear(21*k, 2, bias=False) for k in (1, 2, 6))
            self.pool = nn.Linear(6, 12, bias=False)
            nn.init.xavier_uniform_(self.pool.weight)

    def joint(self, x):
        u, cover, s = x[:, :25], x[:, 25:34], x[:, 34:]
        history = self.driver(u)
        kernels = [layer(s[:, :layer.in_features]) for layer in self.station]
        local = self.pool(nn.functional.silu(torch.cat(kernels, 1)))
        weight = torch.sigmoid(self.reliability(torch.cat((history, cover), 1)))
        hidden = self.output[1](self.output[0](torch.cat((history, weight*local), 1)))
        return (self.output[2](hidden) + self.skip(u)).flatten(), hidden


def reorder(x, year):
    rng = np.random.default_rng(31415+year)
    idx = np.tile(np.arange(6), (len(x), 1))
    for row in idx:
        rng.shuffle(row[1:3])
        rng.shuffle(row[3:6])
    return x[np.arange(len(x))[:, None], idx]


def pool(x):
    means = x.copy()
    means[:, 1:3] = x[:, 1:3].mean(axis=1, keepdims=True)
    means[:, 3:6] = x[:, 3:6].mean(axis=1, keepdims=True)
    return means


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
        times = k[:, None]-np.arange(6)
        np.testing.assert_array_equal(real[:, :3], shuffled[:, :3])
        f['cover'] = scales(real[:, :3], k).reshape(len(k), 9).astype('float32')
        f['driver'] = views['base'][:, :25].copy()
        del f['views']
        f['space'] = real[times].astype('float32')
        f['shuffle'] = shuffled[times].astype('float32')
        f['order'] = reorder(f['space'], year)
        yield f


def inputs(d, view):
    cover = d['cover'] if view != 'base' else np.zeros_like(d['cover'])
    x = d.get(view, d['space'])
    if view == 'base':
        x = np.zeros_like(x)
    elif view == 'mask':
        x = x.copy()
        x[:, :, 3:] = 0.
    return np.column_stack((d['driver'], cover)), x


def matrices(history, val, test, view):
    assert history[-1]['year'] + 1 == val['year'] == test['year'] - 1
    raw = [inputs(d, view) for d in history+[val, test]]
    u = np.concatenate([r[0] for r in raw])
    x = np.concatenate([r[1] for r in raw])
    n = len(u)-len(val['y'])-len(test['y'])
    fit_x = np.concatenate([d['space'] for d in history]) if view == 'order' else x[:n]
    scaler = StandardScaler().fit(fit_x.reshape(-1, 21))
    u = StandardScaler().fit(u[:n]).transform(u)
    for name in ('mean', 'time'):
        if (view == 'base' and name == 'time') or (view == 'order' and name == 'mean'):
            continue
        z = pool(x) if name == 'mean' else x
        z = scaler.transform(z.reshape(-1, 21)).reshape(len(x), -1)
        full = np.column_stack((u, z)).clip(-8, 8)
        assert np.isfinite(full).all()
        yield name, full[:n], full[n:]


def fit(history, val, test, view, out):
    labels = np.concatenate([a['y'] for a in history])
    y = (labels >= 0).astype('float32')
    w = np.array([1., 6., 12., 12.], dtype='float32')[labels+1]
    w /= w.mean()
    preds = {}
    for name, x, z in matrices(history, val, test, view):
        preds[name] = np.mean([fit_gate(x, y, w, z, seed, Temporal) for seed in SEEDS], axis=0)
    if view == 'base':
        preds['time'] = preds['mean']
    if view == 'order':
        with np.load(out / f"fold_{test['year']}_space.npz", allow_pickle=False) as f:
            preds['mean'] = f['mean']
    return preds


def train(qc, cache, out, start, stop):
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
                if file.exists():
                    with np.load(file, allow_pickle=False) as z:
                        preds = {key:z[key] for key in ('mean', 'time')}
                else:
                    preds = fit(data[:-1], val, test, view, out)
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, **preds)
                    tmp.replace(file)
                for name in ('mean', 'time'):
                    scores = preds[name]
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
    qc, cache, out = map(Path, sys.argv[1:4])
    start, stop = map(int, sys.argv[4:6])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    train(qc, cache, out, start, stop)
