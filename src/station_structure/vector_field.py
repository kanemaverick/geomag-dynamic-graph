"""Matched coverage for horizontal magnitude, signed turning and vertical change."""
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

from experiment import choose, metrics
from geo_inputs import frame, scales, spatial
from pulse import fit

VIEWS = ('mask', 'length', 'turn', 'down', 'vector')


def increments(field):
    x, y, z = np.moveaxis(np.asarray(field, dtype=float), -1, 0)
    h = np.hypot(x, y)
    good = np.isfinite(field).all(axis=2) & (h >= 100.)
    valid = good[1:] & good[:-1]
    angle = np.arctan2(x[:-1]*y[1:]-y[:-1]*x[1:], x[:-1]*x[1:]+y[:-1]*y[1:])
    arc = np.sqrt(h[:-1]*h[1:])*angle
    raw = np.stack((np.diff(h, axis=0), arc, np.diff(z, axis=0)), axis=-1)
    result = np.full(field.shape, np.nan)
    result[1:] = np.where(valid[:, :, None], raw, np.nan)
    return result


def components(field):
    return np.arcsinh(increments(field)/10.)


def permute(values, year):
    rng = np.random.default_rng(42+year)
    moved = values.copy()
    for row in moved:
        ok = np.isfinite(row).all(axis=1)
        row[ok] = rng.permutation(row[ok])
    return moved


def statistics(x, lat, lon, stamp, k):
    views = {}
    for i, key in enumerate(('length', 'turn', 'down')):
        views[key] = scales(spatial(x[:, :, i], lat, lon, stamp), k)
    mask = views['length'].copy()
    mask[:, :, 3:] = 0.
    views['mask'] = mask
    vector = mask.copy()
    for i, key in enumerate(('length', 'turn', 'down')):
        np.testing.assert_array_equal(views[key][:, :, :3], mask[:, :, :3])
        for b in range(3):
            start = 3+6*b
            vector[:, :, start+2*i:start+2*i+2] = views[key][:, :, start:start+2]
    views['vector'] = vector
    return views


def blocks(qc, cache, stop):
    with np.load(qc, allow_pickle=False) as z:
        lat, lon, stamp, field, dst = (z[key] for key in ('mlat', 'lon', 'time', 'B', 'dst'))
    assert np.isfinite(lat).all() and np.isfinite(lon).all()
    for year in range(2012, stop+1):
        a = joblib.load(cache / f'raw{year}.joblib')
        sel = (stamp >= np.datetime64(str(year))) & (stamp < np.datetime64(str(year+1)))
        np.testing.assert_array_equal(stamp[sel], a['time'])
        np.testing.assert_array_equal(dst[sel], a['dst'])
        assert np.all(np.diff(a['time']) == np.timedelta64(1, 'h'))
        f = frame(a, 'dst1')
        k = f['k'][f['ok']]
        assert np.all(f['d']==1) and np.all(f['w']==0) and np.all(f['s']==0)
        np.testing.assert_array_equal(f['history'][:, 0], a['dst'][f['k']-1])
        values = components(field[sel])
        views = {}
        for family, v in [('real', values), ('perm', permute(values, year))]:
            for key, block in statistics(v, lat, lon, a['time'], k).items():
                x = np.column_stack((f['x'][f['ok'], :25], block.reshape(len(k), -1)))
                assert np.isfinite(x).all()
                views[family+'_'+key] = x.astype('float32')
        np.testing.assert_array_equal(views['real_mask'], views['perm_mask'])
        yield dict(year=year, issue=k+1, events=f['events'], y=f['y'][f['ok']],
                   gate=f['gate'][f['ok']], views=views)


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
                        preds = {name:z[name] for name in ('real', 'perm')}
                else:
                    real = fit(data[:-1], val, test, 'real_'+view)
                    perm = real if view == 'mask' else fit(data[:-1], val, test, 'perm_'+view)
                    preds = dict(real=real, perm=perm)
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, **preds)
                    tmp.replace(file)
                for name, scores in preds.items():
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
