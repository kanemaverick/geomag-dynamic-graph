"""Cross-fitted station corrections with a fixed driver ensemble."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from dual import fit_gate, SEEDS
from experiment import choose, metrics
from geo_inputs import blocks, VIEWS


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(21, 8, bias=False), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(24, 12, bias=False), nn.SiLU())
        self.out = nn.Linear(12, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, s):
        z = self.encode(s.reshape(-1, 3, 21)).flatten(1)
        return torch.tanh(self.out(self.mix(z))).flatten()


def shift(p, delta):
    assert np.isfinite(delta).all() and np.max(np.abs(delta)) <= 1
    assert np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
    top = p.astype(float) * np.exp(delta.astype(float))
    return np.where(delta == 0, p, top / (top + (1.-p.astype(float))))


def targets(history):
    labels = np.concatenate([a['y'] for a in history])
    y = (labels >= 0).astype('float32')
    w = np.array([1., 6., 12., 12.], dtype='float32')[labels+1]
    return y, w / w.mean()


def first(train, predict):
    assert train['year'] == 2012 and predict['year'] == 2013
    x = train['views']['base']
    scale = StandardScaler().fit(x)
    x = scale.transform(x).clip(-8, 8)
    z = scale.transform(predict['views']['base']).clip(-8, 8)
    y, w = targets([train])
    return np.mean([fit_gate(x, y, w, z, seed) for seed in SEEDS], axis=0)


def past(previous, t, n):
    # The first n predictions of fold t+1 are its validation year t.
    assert t >= 2014
    with np.load(previous / f'fold_{t+1}_base.npz', allow_pickle=False) as f:
        z = f['gate']
        assert len(z) > n
        return z[:n].copy()


def correct(x, y, w, p, test, base, seed):
    torch.manual_seed(seed)
    model = Correction()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    x, y, w, p, test = map(torch.from_numpy, (x, y, w, p, test))
    intercept = torch.logit(p, eps=1e-6)
    for _ in range(8):
        for ix in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            logits = intercept[ix] + model(x[ix])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, y[ix], weight=w[ix])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return shift(base, model(test).numpy())


def fit(history, val, test, view, base):
    assert [a['year'] for a in history] == list(range(2013, test['year']-1))
    assert val['year'] == test['year']-1
    x = np.concatenate([a['views'][view][:, 25:] for a in history])
    scale = StandardScaler().fit(x)
    x = scale.transform(x).clip(-8, 8)
    z = np.vstack([a['views'][view][:, 25:] for a in (val, test)])
    z = scale.transform(z).clip(-8, 8)
    p = np.concatenate([a['oof'] for a in history])
    assert len(p) == len(x) and len(base) == len(z)
    y, w = targets(history)
    return np.mean([correct(x, y, w, p, z, base, seed) for seed in SEEDS], axis=0)


def train(qc, cache, previous, out, start, stop):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    records, data = [], []
    for test in blocks(qc, cache, stop):
        year = test['year']
        if year >= start:
            val = data[-1]
            with np.load(previous / f'fold_{year}_base.npz', allow_pickle=False) as z:
                base = z['gate']
            for view in VIEWS:
                file = out / f'fold_{year}_{view}.npz'
                with np.load(previous / file.name, allow_pickle=False) as old:
                    gate = old['gate']
                if file.exists():
                    with np.load(file, allow_pickle=False) as z:
                        np.testing.assert_array_equal(gate, z['gate'])
                        offset = z['offset']
                else:
                    offset = base if view == 'base' else fit(data[1:-1], val, test, view, base)
                    tmp = file.with_suffix('.tmp.npz')
                    np.savez(tmp, gate=gate, offset=offset)
                    tmp.replace(file)
                assert np.all(offset >= shift(base, -np.ones_like(base))-1e-12)
                assert np.all(offset <= shift(base, np.ones_like(base))+1e-12)
                for name, scores in [('gate', gate), ('offset', offset)]:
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
        if 2013 <= year <= stop-2:
            file = out / 'first.npy'
            if year == 2013:
                if not file.exists():
                    assert start == 2015
                    tmp = out / 'first.tmp.npy'
                    np.save(tmp, first(data[0], test))
                    tmp.replace(file)
                test['oof'] = np.load(file, allow_pickle=False)
            else:
                test['oof'] = past(previous, year, len(test['y']))
            assert test['oof'].shape == test['y'].shape and np.isfinite(test['oof']).all()
        data.append(test)


if __name__ == '__main__':
    qc, cache, previous, out = map(Path, sys.argv[1:5])
    start, stop = map(int, sys.argv[5:7])
    assert (start, stop) in ((2015, 2021), (2022, 2024))
    train(qc, cache, previous, out, start, stop)
