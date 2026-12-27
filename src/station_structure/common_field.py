"""Separate full-network summaries from simultaneous magnetic-latitude contrasts."""
import json
from pathlib import Path
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch

from experiment import choose, metrics
from geo_inputs import frame, scales
from vector_field import components, permute, statistics
from pulse import fit
from dual import SEEDS
from split_station import Split, Sham, VIEWS as SPLIT_VIEWS

VIEWS = ('mask', 'common', 'contrast', 'full', 'vector')


REPEAT = ('real_rotate', 'real_vector', 'perm_rotate', 'perm_vector', 'real_full')
NEW_SEEDS = (59, 71, 89)
BASIS = ('vector', 'rotate', 'shift', 'pool', 'full')
HELMERT = np.array([[1., 1., 1.], [1., -1., 0.], [1., 1., -2.]]) / np.sqrt([[3.], [2.], [6.]])


def basis_views(original):
    """Factor coordinate choice and replacement of the equal-band common mode."""
    vector, full = original['vector'], original['full']
    q = vector[:, :3]
    b = vector[:, 3:].reshape(-1, 3, 6)
    g = full[:, 3:9]
    rotate = HELMERT @ b
    shift = b + (g[:, None, :] - b.mean(axis=1, keepdims=True))
    pool = rotate.copy()
    pool[:, 0] = np.sqrt(3.) * g
    np.testing.assert_allclose(HELMERT.T @ rotate, b, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(HELMERT.T @ pool, shift, atol=1e-12, rtol=1e-12)
    ans = dict(vector=vector, full=full)
    for name, values in [('rotate', rotate), ('shift', shift), ('pool', pool)]:
        ans[name] = np.column_stack((q, values.reshape(len(q), 18)))
    return ans


def summarize(x):
    valid = np.isfinite(x)
    assert np.array_equal(valid.any(axis=2), valid.all(axis=2))
    n = valid[:, :, 0].sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(x, axis=1)
    strength = np.nansum(abs(x), axis=1) / n.clip(min=1)[:, None]
    six = np.stack((med, strength), axis=2).reshape(len(x), 6)
    return n, np.where(n[:, None] >= 2, six, 0.)


def decompose(values, lat, global_stats):
    groups = np.digitize(abs(lat), [40, 60])
    counts, band = zip(*(summarize(values[:, groups == i]) for i in range(3)))
    count = np.column_stack(counts)
    sizes = np.bincount(groups, minlength=3)
    assert np.all(sizes > 0)
    coverage = count / sizes
    low, middle, high = band
    ok = count >= 2
    d1 = np.where(ok[:, :2].all(1)[:, None], (low-middle)/np.sqrt(2.), 0.)
    d2 = np.where(ok.all(1)[:, None], (low+middle-2*high)/np.sqrt(6.), 0.)
    full = np.column_stack((coverage, global_stats, d1, d2))
    mask = full.copy()
    mask[:, 3:] = 0.
    common = full.copy()
    common[:, 9:] = 0.
    contrast = full.copy()
    contrast[:, 3:9] = 0.
    return dict(mask=mask, common=common, contrast=contrast, full=full,
                vector=np.column_stack((coverage, *band)))


def blocks(qc, cache, stop, basis=False):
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
        global_stats = summarize(values)[1]
        views = {}
        for family, v in [('real', values), ('perm', permute(values, year))]:
            prior = statistics(v, lat, lon, a['time'], k)
            np.testing.assert_allclose(summarize(v)[1], global_stats, rtol=1e-12, atol=1e-12)
            raw_views = decompose(v, lat, global_stats)
            if basis:
                raw_views = basis_views(raw_views)
            for key, raw in raw_views.items():
                block = scales(raw, k)
                if key in ('mask', 'vector'):
                    np.testing.assert_array_equal(block.astype('float32'), prior[key].astype('float32'))
                x = np.column_stack((f['x'][f['ok'], :25], block.reshape(len(k), -1)))
                assert np.isfinite(x).all()
                views[family+'_'+key] = x.astype('float32')
        for view in (() if basis else ('common', 'mask')):
            np.testing.assert_array_equal(views['real_'+view], views['perm_'+view])
        yield dict(year=year, issue=k+1, events=f['events'], y=f['y'][f['ok']],
                   gate=f['gate'][f['ok']], views=views)


def repeat_fold(previous, data, val, test, view):
    family, key = view.split('_')
    file = previous / f"fold_{test['year']}_{key}.npz"
    with np.load(file, allow_pickle=False) as fold:
        old = fold[family]
    new = fit(data, val, test, view, seeds=NEW_SEEDS)
    assert old.shape == new.shape
    return dict(old=old, new=new)


def split_fold(previous, data, val, test, view):
    assert view in SPLIT_VIEWS
    family, kind = view.split('_')
    key = family + '_rotate'
    if kind == 'joint':
        with np.load(previous / f"fold_{test['year']}_{key}.npz", allow_pickle=False) as fold:
            return {name: fold[name] for name in ('old', 'new')}
    factory = Split if kind == 'split' else Sham
    return {name: fit(data, val, test, key, seeds=seeds, factory=factory)
            for name, seeds in [('old', SEEDS), ('new', NEW_SEEDS)]}


def train(qc, cache, previous, out, start, stop, basis=False, repeat=False, split=False):
    assert sum((basis, repeat, split)) <= 1
    families = ('old', 'new') if repeat or split else ('real', 'perm')
    inputs = SPLIT_VIEWS if split else REPEAT if repeat else BASIS if basis else VIEWS
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    records, data = [], []
    reuse = ('vector', 'full') if basis else ('mask', 'vector')
    for test in blocks(qc, cache, stop, basis or repeat or split):
        year = test['year']
        if year >= start:
            val = data[-1]
            for view in inputs:
                file = out / f'fold_{year}_{view}.npz'
                if file.exists():
                    with np.load(file, allow_pickle=False) as z:
                        preds = {name:z[name] for name in families}
                else:
                    if split:
                        preds = split_fold(previous, data[:-1], val, test, view)
                    elif repeat:
                        preds = repeat_fold(previous, data[:-1], val, test, view)
                    elif view in reuse:
                        with np.load(previous / file.name, allow_pickle=False) as old:
                            preds = {name:old[name] for name in ('real', 'perm')}
                    else:
                        real = fit(data[:-1], val, test, 'real_'+view)
                        perm = real if view == 'common' else fit(data[:-1], val, test, 'perm_'+view)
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
    qc, cache, previous, out = map(Path, sys.argv[1:5])
    start, stop = map(int, sys.argv[5:7])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    assert sys.argv[7:] in ([], ['--basis'], ['--repeat'], ['--split'])
    train(qc, cache, previous, out, start, stop, basis='--basis' in sys.argv[7:],
          repeat='--repeat' in sys.argv[7:], split='--split' in sys.argv[7:])
