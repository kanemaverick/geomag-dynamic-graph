"""Paired station ablations. All issue indices denote the last completed bin."""
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from edges import adjacency
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'early_alert'))
import sw_linear
from inputs import DEFAULT, quiet

SEEDS = (17, 29, 43)
MODES = ('base', 'mask', 'identity', 'static', 'dynamic')
BANDS = [-60, -40, 0, 40, 60]


def median(x, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered')
        return np.nanmedian(x, axis=axis)


def station_stats(x, lat):
    """Twelve robust summaries. x is [batch,24,stations], oldest first."""
    assert x.shape[1:] == (24, len(lat)) and np.isfinite(lat).all()
    good = np.isfinite(x)
    n = good.sum(1).clip(min=1)
    t = np.arange(24)[None, :, None]
    centered = (t - ((good*t).sum(1)/n)[:, None]) * good
    den = (centered**2).sum(1)
    trend = (np.nan_to_num(x)*centered).sum(1)/np.where(den > 0, den, np.nan)
    xc = x - (np.nansum(x, 1)/n)[:, None]
    common = median(xc, 2)[:, :, None]
    yc = np.where(good, common, 0.)
    yc = (yc - (yc.sum(1)/n)[:, None])*good
    xc = np.nan_to_num(xc)
    norm = np.sqrt((xc**2).sum(1)*(yc**2).sum(1))
    corr = (xc*yc).sum(1)/np.where(norm > 0, norm, np.nan)
    recent = median(x[:, -6:], 1)
    earlier = median(x[:, -12:-6], 1)
    now = x[:, -1]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered')
        q1, q3 = np.nanpercentile(now, [25, 75], axis=1)
    high = abs(lat) >= 60
    low = abs(lat) < 40
    def med(a):
        return median(a, 1)
    auroral = med(recent[:, high])
    cols = [med(now), med(recent), med(median(x, 1)), med(trend),
            q3-q1, med(corr), auroral, med(trend[:, high]),
            auroral-med(recent[:, ~(low | high)]),
            med(recent[:, lat > 0])-med(recent[:, lat < 0]),
            med(recent[:, low]), med(recent-earlier)]
    return np.nan_to_num(np.column_stack(cols))


def segment(path, start, stop):
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in ('time', 'codes', 'B', 'mlat', *DEFAULT)}
    grid = np.arange(f'{start}-01-01', f'{stop}-01-01', dtype='datetime64[h]')
    sel = (a['time'] >= grid[0]) & (a['time'] <= grid[-1])
    for k in ('time', 'B', *DEFAULT):
        a[k] = a[k][sel]
    assert np.array_equal(a['time'], grid) and np.isfinite(a['dst']).all()
    d = a['dst']
    risk = quiet(d)
    events = np.flatnonzero((d <= -50) & np.r_[False, risk[:-1]])
    ix = np.arange(59, len(d)-3)
    ix = ix[risk[ix]]
    field = np.hypot(a['B'][:, :, 0], a['B'][:, :, 1])
    delta = np.diff(field, axis=0, prepend=np.nan)
    delta[np.ix_(grid == np.datetime64('2020-01-01T00'),
                 np.isin(a['codes'], ['LSA', 'WMQ']))] = np.nan
    a.update(delta=delta, ix=ix, events=events)
    del a['B']
    return a


def design(a, lag=0):
    idx, lat = a['ix'], a['mlat']
    win = idx[:, None] - np.arange(24)
    base = sw_linear.features({k: np.nan_to_num(a[k][win], nan=v) for k, v in DEFAULT.items()})
    delta = a['delta']
    group = np.digitize(lat, BANDS)
    centers = np.array([lat[group == g].mean() for g in range(6)])
    geo = np.exp(-abs(centers[:, None]-centers[None, :])/30.)
    zones = np.column_stack([median(delta[:, group == g], 1) for g in range(6)])
    frac = np.column_stack([np.isfinite(delta[:, group == g]).mean(1) for g in range(6)])
    j = win[:, ::-1] - lag
    stats = np.vstack([station_stats(delta[j[i:i+512]], lat) for i in range(0, len(j), 512)])
    rates = np.isfinite(delta).mean(1)
    mask = np.c_[rates[j[:, -1]], rates[j].mean(1), frac[j[:, -1]]]
    x = zones[j]
    # Scale in fixed units of 10 nT. Keep missingness separate from the signal.
    nodes = np.concatenate([frac[j].transpose(0, 2, 1),
                            np.nan_to_num(x.transpose(0, 2, 1)/10.).clip(-10, 10)], 2)
    adj = {m: np.vstack([adjacency(x[k:k+1024], geo, m)
                         for k in range(0, len(j), 1024)]) for m in MODES[2:]}
    return np.column_stack([base, mask, stats]), nodes, adj


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(48, 12, bias=False), nn.ReLU())
        self.mix = nn.Sequential(nn.Linear(24, 6, bias=False), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(25+36, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, base, node, edges):
        h = self.encode(node)
        msg = self.mix(torch.cat([h, edges @ h], 2))
        return self.readout(torch.cat([base, msg.flatten(1)], 1)).squeeze(1)


def tensors(data, mode, scaler):
    x, nodes, adj = data
    base = scaler.transform(x)[:, :25]
    z = nodes.copy()
    if mode == 'base':
        z[:] = 0
    if mode == 'mask':
        z[:, :, 24:] = 0
    edge = adj.get(mode, adj['identity'])
    if mode == 'base':
        edge = np.zeros_like(edge)
    return tuple(torch.tensor(a, dtype=torch.float32) for a in (base, z, edge))


def linear_data(data, mode, scaler):
    x = scaler.transform(data[0])
    x[:, {'base': 25, 'mask': 33, 'values': 45}[mode]:] = 0
    return x


def train(a):
    data = design(a)
    label = np.isin(a['ix'][:, None]+[1, 2, 3], a['events'])
    assert label.sum(1).max() <= 1
    y = label.any(1).astype(float)
    weight = 1 + label @ np.array([5., 11., 11.])
    weight /= weight.mean()
    scale = StandardScaler().fit(data[0])
    fitted = {}
    for mode in ('base', 'mask', 'values'):
        x = linear_data(data, mode, scale)
        lr = LogisticRegression(solver='liblinear', C=.1, random_state=42, max_iter=1000)
        fitted['lr_'+mode] = lr.fit(x, y, sample_weight=weight)
    print('training', len(y), label.sum(0), flush=True)
    target = torch.tensor(y, dtype=torch.float32)
    weights = torch.tensor(weight, dtype=torch.float32)
    for mode in MODES:
        inputs = tensors(data, mode, scale)
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = Network()
            optim = torch.optim.AdamW(net.parameters(), lr=.003)
            for _ in range(8):
                for i in torch.randperm(len(y)).split(512):
                    optim.zero_grad()
                    logits = net(*(x[i] for x in inputs))
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logits, target[i], weight=weights[i])
                    loss.backward()
                    optim.step()
            fitted[f'g_{mode}_{seed}'] = net.eval()
            print(mode, seed, flush=True)
    return scale, fitted


@torch.no_grad()
def predict(a, model, lag=0):
    scale, fitted = model
    data = design(a, lag)
    scores = {}
    for mode in ('base', 'mask', 'values'):
        name = 'lr_'+mode
        scores[name] = fitted[name].predict_proba(linear_data(data, mode, scale))[:, 1]
    for mode in MODES:
        inputs = tensors(data, mode, scale)
        seeds = []
        for seed in SEEDS:
            name = f'g_{mode}_{seed}'
            scores[name] = fitted[name](*inputs).sigmoid().numpy().astype(float)
            seeds.append(scores[name])
        scores['g_'+mode] = np.mean(seeds, axis=0)
    assert all(np.isfinite(s).all() for s in scores.values())
    return scores
