"""Signed peak excursion and subsequent change on complete six-increment paths."""
import json
from pathlib import Path
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import consistency
from common_field import HELMERT
from experiment import choose, metrics
from geo_inputs import frame
from low_rank import logistic
from pulse import fold_arrays
from vector_field import increments

VIEWS = ('mask', 'net', 'peak', 'unsigned', 'reverse')


def excursion(path):
    # (..., time, component). Ties go to the first excursion.
    cumulative = np.cumsum(path, axis=-2)
    index = np.argmax(abs(cumulative), axis=-2, keepdims=True)
    peak = np.take_along_axis(cumulative, index, axis=-2).squeeze(-2)
    return np.stack((peak, cumulative[..., -1, :]-peak), axis=-1)


def channels(paths):
    windows = []
    for width in (2, 4, 6):
        x = paths[:, :, -width:, :]
        net = np.stack((x.sum(axis=2), abs(x).mean(axis=2)), axis=-1)
        peak = excursion(x)
        reverse = excursion(x[:, :, ::-1, :])
        windows.append(np.stack((net, peak, abs(peak), reverse), axis=2))
    values = np.stack(windows, axis=3)
    return np.arcsinh(values.reshape(*paths.shape[:2], 4, 3, 6)/10.)


def rearrange(values, valid, rng):
    moved = values.copy()
    for row, keep in zip(moved, valid, strict=True):
        row[keep] = rng.permutation(row[keep])
    return moved


def pool(values, valid, bands):
    coverage, stats = [], []
    for band in range(3):
        select = bands == band
        assert select.any()
        n = valid[:, select].sum(axis=1)
        coverage.append(n/select.sum())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(values[:, select], axis=1)
        stats.append(np.where((n >= 2)[:, None, None, None], med, 0.))
    q = np.column_stack(coverage)
    transformed = HELMERT @ np.stack(stats, axis=-2)
    out = np.zeros((len(q), 5, 3, 21))
    out[:, :, :, :3] = q[:, None, None, :]
    out[:, 1:, :, 3:] = transformed.reshape(len(q), 4, 3, 18)
    assert np.isfinite(out).all()
    return out


def features(delta, lat, k, year, chunk=512, agreement=False):
    assert k.min() >= 6 and k.max() < len(delta) and np.all(np.diff(k) > 0)
    bands = np.digitize(abs(lat), [40, 60])
    rng = np.random.default_rng(42+year)
    for start in range(0, len(k), chunk):
        times = k[start:start+chunk]
        paths = delta[times[:, None]-np.arange(5, -1, -1)].swapaxes(1, 2)
        valid = np.isfinite(paths).all(axis=(2, 3))
        paths[~valid] = np.nan
        v = consistency.summarize(paths) if agreement else channels(paths)
        aggregate = consistency.pool if agreement else pool
        real = aggregate(v, valid, bands)
        perm = aggregate(rearrange(v, valid, rng), valid, bands)
        np.testing.assert_array_equal(real[:, :, :, :3], perm[:, :, :, :3])
        yield real, perm


def blocks(qc, cache, stop, agreement=False):
    views_order = consistency.VIEWS if agreement else VIEWS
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
        chunks = features(increments(field[sel]), lat, k, year, agreement=agreement)
        views = {}
        for tag, parts in zip(('real', 'perm'), zip(*chunks), strict=True):
            station = np.concatenate(parts)
            for i, key in enumerate(views_order):
                x = np.column_stack((f['x'][f['ok'], :25], station[:, i].reshape(len(k), 63)))
                assert np.isfinite(x).all()
                views[tag+'_'+key] = x.astype('float32')
        np.testing.assert_array_equal(views['real_mask'], views['perm_mask'])
        yield dict(year=year, issue=k+1, events=f['events'], y=f['y'][f['ok']],
                   gate=f['gate'][f['ok']], views=views)


def train(qc, cache, out, start, stop, previous=None):
    views_order = consistency.VIEWS if previous is not None else VIEWS
    source = blocks(qc, cache, stop, agreement=previous is not None)
    train_blocks(source, out, start, views_order, previous)


def train_blocks(source, out, start, views_order, previous=None, reuse=None, shared=('mask',)):
    if reuse is None:
        reuse = {} if previous is None else {
            (v, g): (v, g) for v in ('mask', 'net') for g in ('real', 'perm')}
    assert not reuse or previous is not None
    out.mkdir(parents=True, exist_ok=True)
    records, data = [], []
    for test in source:
        year = test['year']
        if year >= start:
            val = data[-1]
            for view in views_order:
                file = out / f'fold_{year}_{view}.npz'
                if not file.exists():
                    pred = {}
                    for group in ('real', 'perm'):
                        if (view, group) in reuse:
                            old_view, key = reuse[view, group]
                            with np.load(previous / f'fold_{year}_{old_view}.npz',
                                         allow_pickle=False) as old:
                                pred[group] = old[key]
                        elif group == 'perm' and view in shared:
                            for block in data + [test]:
                                np.testing.assert_array_equal(block['views']['real_'+view],
                                                              block['views']['perm_'+view])
                            pred[group] = pred['real']
                        else:
                            arrays = fold_arrays(data[:-1], val, test, group+'_'+view)
                            pred[group] = logistic(*arrays)
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, **pred)
                    tmp.replace(file)
                with np.load(file, allow_pickle=False) as z:
                    for group in ('real', 'perm'):
                        scores_all = z[group]
                        a, b = np.split(scores_all, [len(val['y'])])
                        assert len(b) == len(test['issue']) and np.isfinite(scores_all).all()
                        threshold, row_val = choose(val, a)
                        for rule in ('cool3', 'merge24'):
                            records.append(dict(year=year, model=group+'_'+view, rule=rule,
                                                val_false=row_val['false'], val_raw=row_val['raw'],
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
    assert len(sys.argv) == 6 or (len(sys.argv) == 8 and sys.argv[6] == '--agreement')
    train(qc, cache, out, start, stop, previous=Path(sys.argv[7]) if len(sys.argv) == 8 else None)
