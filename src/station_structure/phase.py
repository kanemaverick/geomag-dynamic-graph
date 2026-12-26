"""Second batch. Train station response regressions and disjoint event-time classes."""
from pathlib import Path
import sys
import time
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from geo_inputs import frame, scales, station_delta
from dual import Dual, fit_gate, SEEDS
from experiment import choose, metrics

VIEWS = ('base', 'mask', 'signal', 'residual', 'relocated')


def forcing(wind, time, lon):
    bz, speed = wind['bz'], wind['speed']
    x = np.column_stack((speed*np.maximum(-bz, 0.)/1000., speed, bz,
                         wind['density'], wind['pressure']))
    pad = np.vstack((np.zeros((2, 5)), x))
    history = np.column_stack((pad[2:], pad[1:-1], pad[:-2]))
    phase = (time.astype('datetime64[h]').astype(np.int64) % 24)*np.pi/12
    # Sine and cosine span the same subspace at every longitude. Rotate per station.
    return history, phase[:, None] + np.deg2rad(lon)[None, :]


def residuals(data, ntrain):
    assert 0 < ntrain < len(data)
    delta = np.vstack([d['delta'] for d in data])
    u = np.vstack([d['wind'] for d in data])
    angle = np.vstack([d['angle'] for d in data])
    border = sum(len(d['delta']) for d in data[:ntrain])
    out = delta.copy()
    for i in range(delta.shape[1]):
        good = np.isfinite(delta[:border, i])
        target = delta[:border, i][good]
        if len(target) < 100:
            out[:, i] -= target.mean() if len(target) else 0.
            continue
        x = np.column_stack((u, np.cos(angle[:, i]), np.sin(angle[:, i])))
        scale = StandardScaler().fit(x[:border][good])
        ridge = Ridge(alpha=10.).fit(scale.transform(x[:border][good]), target)
        out[:, i] -= ridge.predict(scale.transform(x))
    return np.split(out, np.cumsum([len(d['delta']) for d in data[:-1]]))


def features(x, lat):
    groups = np.digitize(abs(lat), [40, 60])
    valid, med, cols, masks = [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for i in range(3):
            z = x[:, groups == i]
            n = np.isfinite(z).sum(1)
            masks.append(n/z.shape[1])
            valid.append(n >= 2)
            center = np.nanmedian(z, 1)
            med.append(center)
            cols.append((center, np.nanmean(abs(z), 1), (z < 0).sum(1)/n.clip(min=1),
                         np.nanmedian(abs(z-center[:, None]), 1)))
    terms = []
    for i in range(3):
        terms.extend(np.where(valid[i], v, 0.) for v in cols[i])
        for j in (2, 0):
            usable = valid[i] & np.r_[False, valid[j][:-1]]
            terms.append(np.where(usable, med[i]-np.r_[0., med[j][:-1]], 0.))
    return np.column_stack(masks), np.column_stack(terms)


def load_years(qc, cache, stop):
    with np.load(qc, allow_pickle=False) as z:
        lat, lon, stamp, field = (z[key] for key in ('mlat', 'lon', 'time', 'B'))
    for year in range(2012, stop+1):
        a = joblib.load(cache/f'raw{year}.joblib')
        sel = (stamp >= np.datetime64(str(year))) & (stamp < np.datetime64(str(year+1)))
        np.testing.assert_array_equal(stamp[sel], a['time'])
        delta = station_delta(field[sel])
        delta[:2] = np.nan
        wind, angle = forcing(a['wind'], a['time'], lon)
        f = frame(a, 'dst1')
        k = f['k'][f['ok']]
        y, stale = f['y'][f['ok']], f['stale'][f['ok']]
        assert not np.any((y >= 0) & stale)
        labels = np.select((stale, y == 0, y > 0), (1, 2, 3), default=0)
        cover, signal = features(delta, lat)
        yield dict(year=year, delta=delta, wind=wind, angle=angle, lat=lat, issue=k+1,
                   y=y, labels=labels, gate=f['gate'][f['ok']], events=f['events'],
                   base=f['x'][f['ok'], :25], cover=cover, signal=signal)


def design(d, view, residual):
    cover = d['cover'] if view != 'base' else np.zeros_like(d['cover'])
    if view == 'signal':
        s = d['signal']
    elif view in ('residual', 'relocated'):
        lat = d['lat']
        if view == 'relocated':
            lat = np.random.default_rng(42).permutation(lat)
        s = features(residual, lat)[1]
    else:
        s = np.zeros_like(d['signal'])
    z = scales(np.column_stack((cover, s)), d['issue']-1)
    x = np.column_stack((d['base'], z.reshape(len(z), -1))).astype('float32')
    assert np.isfinite(x).all()
    return x


def phase_fit(x, y, w, test, seed):
    torch.manual_seed(seed)
    model = Dual()
    model.output[-1] = nn.Linear(12, 4)
    model.skip = nn.Linear(25, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    x, y, w, test = map(torch.from_numpy, (x, y, w, test))
    for _ in range(8):
        for ix in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            logits = model(x[ix]).reshape(-1, 4)
            loss = nn.functional.cross_entropy(logits, y[ix], reduction='none')
            (loss*w[ix]).mean().backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return model(test).reshape(-1, 4).softmax(1)[:, 2:].sum(1).numpy()


def run(qc, cache, previous, out, start, stop):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True, parents=True)
    records, data = [], []
    for test in load_years(qc, cache, stop):
        data.append(test)
        year = test['year']
        if year < start:
            continue
        val = data[-2]
        res = residuals(data, len(data)-2)
        labels = np.concatenate([d['labels'] for d in data[:-2]])
        for view in VIEWS:
            matrices = [design(d, view, e) for d, e in zip(data, res)]
            x = np.vstack(matrices[:-2])
            scale = StandardScaler().fit(x)
            x = scale.transform(x).clip(-8, 8)
            z = scale.transform(np.vstack(matrices[-2:])).clip(-8, 8)
            for family in ('binary', 'phase'):
                file = out/f'{family}_{year}_{view}.npy'
                if file.exists():
                    scores = np.load(file, allow_pickle=False)
                elif family == 'binary' and view in ('base', 'mask'):
                    with np.load(previous/f'fold_{year}_{view}.npz', allow_pickle=False) as old:
                        scores = old['gate']
                else:
                    if family == 'binary':
                        y, weights, fitter = (labels >= 2).astype('float32'), [1, 1, 6, 12], fit_gate
                    else:
                        y, weights, fitter = labels.astype('int64'), [1, 4, 6, 12], phase_fit
                    w = np.asarray(weights, dtype='float32')[labels]
                    w /= w.mean()
                    scores = np.mean([fitter(x, y, w, z, seed) for seed in SEEDS], 0)
                assert len(scores) == len(z) and np.isfinite(scores).all()
                if not file.exists():
                    temp = file.with_suffix('.tmp.npy')
                    np.save(temp, scores)
                    temp.replace(file)
                a, b = np.split(scores, [len(val['y'])])
                threshold, row = choose(val, a)
                for rule in ('cool3', 'merge24'):
                    records.append(dict(year=year, model=family+'_'+view, rule=rule,
                                        val_false=row['false'], val_raw=row['raw'],
                                        threshold=threshold, **metrics(test, b >= threshold, rule)))
                print(year, view, family, len(records)//2, flush=True)
                pd.DataFrame(records).to_csv(out/f'annual_{start}.csv', index=False, lineterminator='\n')
                progress = out/'progress.tmp'
                progress.write_text(json.dumps(dict(year=year, view=view, done=len(records)//2,
                                                    updated=time.time())), encoding='utf-8')
                progress.replace(out/'progress.json')


if __name__ == '__main__':
    qc, cache, previous, out = map(Path, sys.argv[1:5])
    start, stop = map(int, sys.argv[5:])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    run(qc, cache, previous, out, start, stop)
