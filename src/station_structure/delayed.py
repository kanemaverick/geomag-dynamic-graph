"""Train an auxiliary head on delayed changes. Never feed them to the classifier."""
from pathlib import Path
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from dual import Dual, SEEDS
from experiment import choose, metrics
from geo_inputs import blocks, VIEWS


def target(dst, issue):
    k = np.asarray(issue) - 1
    assert k.min() >= 1 and k.max() < len(dst)
    d = np.asarray(dst, dtype=np.float64)
    return d[k] - d[k-1]


def normalize(delta):
    valid = np.isfinite(delta)
    assert valid.any()
    mean = delta[valid].mean()
    sd = delta[valid].std() or 1.
    z = np.where(valid, (delta-mean)/sd, 0).astype('float32')
    return z, valid, mean, sd


def fit_aux(x, y, w, delta, test, seed, weight=.2):
    torch.manual_seed(seed)
    model = Dual()
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(12, 1)
    opt = torch.optim.AdamW([*model.parameters(), *head.parameters()],
                            lr=.003, weight_decay=.01)
    z, mask, mean, sd = normalize(delta)
    x, y, w, z, mask, test = map(torch.from_numpy, (x, y, w, z, mask, test))
    for _ in range(8):
        for ix in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            logits, hidden = model.joint(x[ix])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y[ix], weight=w[ix])
            valid = mask[ix]
            err = nn.functional.huber_loss(head(hidden).flatten(), z[ix], reduction='none')
            loss = loss + weight * (err * valid).sum() / valid.sum().clamp_min(1)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        logits, hidden = model.joint(test)
        return torch.sigmoid(logits).numpy(), head(hidden).flatten().numpy()*sd + mean


def fit(history, val, test, view):
    assert history[-1]['year'] + 1 == val['year'] == test['year'] - 1
    x = np.concatenate([a['views'][view] for a in history])
    labels = np.concatenate([a['y'] for a in history])
    delta = np.concatenate([a['delta'] for a in history])
    y = (labels >= 0).astype('float32')
    w = np.array([1., 6., 12., 12.], dtype='float32')[labels+1]
    w /= w.mean()
    scale = StandardScaler().fit(x)
    x = scale.transform(x).clip(-8, 8)
    both = np.vstack((val['views'][view], test['views'][view]))
    z = scale.transform(both).clip(-8, 8)
    pairs = [fit_aux(x, y, w, delta, z, seed) for seed in SEEDS]
    return tuple(np.mean(values, axis=0) for values in zip(*pairs))


def train(qc, cache, previous, out, start, stop):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True, parents=True)
    records, data = [], []
    for test in blocks(qc, cache, stop):
        year = test['year']
        if year >= start:
            val = data[-1]
            for view in VIEWS:
                file = out / f'fold_{year}_{view}.npz'
                with np.load(previous / file.name, allow_pickle=False) as old:
                    gate = old['gate']
                if file.exists():
                    with np.load(file, allow_pickle=False) as saved:
                        np.testing.assert_array_equal(saved['gate'], gate)
                        aux, estimate = saved['aux'], saved['estimate']
                else:
                    aux, estimate = fit(data[:-1], val, test, view)
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, gate=gate, aux=aux, estimate=estimate)
                    tmp.replace(file)
                assert np.isfinite(estimate).all() and estimate.shape == gate.shape
                for name, scores in [('gate', gate), ('aux', aux)]:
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
                progress = out / 'progress.tmp'
                progress.write_text(json.dumps(dict(year=year, view=view, done=len(records)//2,
                                                    updated=time.time())), encoding='utf-8')
                progress.replace(out / 'progress.json')
        if year <= stop-2:
            dst = joblib.load(cache / f'raw{year}.joblib')['dst']
            test['delta'] = target(dst, test['issue'])
        data.append(test)


if __name__ == '__main__':
    qc, cache, previous, out = map(Path, sys.argv[1:5])
    start, stop = map(int, sys.argv[5:])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    train(qc, cache, previous, out, start, stop)
