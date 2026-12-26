"""Forward-only detection and annual validation locks for the three-hour task."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import driver
import response

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'quiet_alert'))
import signals
import freeze
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

YEARS = range(2015, 2026)
NEW = ('solar', 'joint_jump', 'ungated')


def prepare(raw, lag=0):
    a = signals.pack(raw, lag)
    i = a['ix']
    wind = driver.features(*(raw[k][i[:, None]-np.arange(5, -1, -1)]
                             for k in ('bz', 'speed', 'pressure')))
    r = i[:, None]-lag-np.arange(3, -1, -1)
    geo = np.vstack([response.features(raw['delta'][r[j:j+2048]], raw['mlat'])
                     for j in range(0, len(r), 2048)])
    a['x'] = np.column_stack((a['x'], wind, geo))
    assert np.isfinite(a['x']).all() and a['x'].shape[1] == 43
    a['field'] = raw['delta'][:, abs(raw['mlat']) <= 55]
    a['electric'] = raw['speed']*np.maximum(0., -raw['bz'])/1000.
    return a


def detect(ix, field, minimum=10):
    block = field[ix]
    n = np.isfinite(block).sum(1)
    med = response._nanmedian_last_axis(block)
    ok = (n >= 10) & (med >= minimum) & ((block > 0).sum(1)*10 >= 7*n)
    jumps = {}
    ready = 0
    for j, peak in zip(ix[ok], med[ok]):
        if j >= ready:
            jumps[j] = peak
            ready = j+24
    return jumps


def annual(data, year, lag=0):
    a = signals.split(data, year, year+1)
    start = np.searchsorted(data['time'], a['time'][0])
    sl = slice(start, start+len(a['time']))
    field = data['field'][sl]
    jumps = detect(a['ix'], field)
    peak = np.zeros(len(field))
    for j, amp in jumps.items():
        peak[j+lag:j+lag+3] = amp
    ix = a['ix']
    return dict(a, quiet=a['g'], g=peak[ix] > 0, amp=peak[ix],
                electric=data['electric'][sl][ix], jumps=jumps, field=field)


def train(a):
    y = np.isin(a['ix'][:, None]+[1, 2, 3], a['events'])
    assert y.sum(1).max() == 1
    w = 1. + y @ np.array([5., 11., 11.])
    scale = StandardScaler().fit(a['x'])
    x = scale.transform(a['x'])
    models = {}
    for name in ('base', 'joint', 'solar', 'joint_jump'):
        lr = LogisticRegression(solver='liblinear', C=.1, random_state=42, max_iter=1000)
        models[name] = lr.fit(columns(x, name), y.any(1), sample_weight=w/w.mean())
    return scale, models


def columns(x, name):
    if name in ('base', 'joint'):
        return signals.subset(x[:, :35], name)
    if name == 'solar':
        return np.c_[x[:, :25], x[:, 35:39]]
    assert name == 'joint_jump'
    return x


def predict(a, model):
    scale, models = model
    x = scale.transform(a['x'])
    s = {m: lr.predict_proba(columns(x, m))[:, 1] for m, lr in models.items()}
    s['ungated'] = s['joint_jump']
    return s


def opportunity(a, name):
    if name == 'ungated':
        return a['g']
    return a['g'] & (a['electric'] >= 3)


def floor(score, negative):
    if not negative.any():
        return .99
    return max(.99, np.nextafter(score[negative].max(), np.inf))


def activate(a, s, base_cut, name, threshold, fallback):
    b = s['base'] >= base_cut
    if name == 'base' or fallback:
        return b
    if name == 'joint':
        return np.where(a['quiet'], s[name] >= threshold, b)
    if name == 'fixed_rule':
        return b | ((a['amp'] >= 20) & (a['electric'] >= 5))
    return b | (opportunity(a, name) & (s[name] >= threshold))


def lock_year(year, a, s):
    old = dict(a, g=a['quiet'])
    # Only the previous joint comparator needs a second validation search.
    cuts = freeze.lock(a, {'base': s['base']}).set_index('rule')
    rows = []
    ctx = freeze.context(a)
    negative = ~np.isin(a['ix'], list(ctx[-1]))
    for rule in freeze.RULES:
        cut = cuts.loc[rule, 'threshold']
        base = s['base'] >= cut
        b, _, _, f, _ = freeze.evaluate(a, base, rule, ctx, verify=True)
        old_ctx = freeze.context(old)
        ref = freeze.evaluate(old, base, rule, old_ctx)[0]
        outside = base & ~old['g']
        ranked = np.unique(s['joint'][old['g']])[::-1]
        choices = []
        for v in np.r_[np.nextafter(ranked[0], np.inf), ranked[:104-int(outside.sum())]]:
            mask = activate(a, s, cut, 'joint', v, False)
            if mask.sum() > 104:
                break
            c = freeze.evaluate(old, mask, rule, old_ctx)[0]
            if freeze.within(c, ref):
                choices.append((c['g_early'], c['early'], c['hits'], -c['false'], -c['raw'], v))
        for name in ('base', 'joint', *NEW, 'fixed_rule'):
            fallback, v = False, cut
            if name == 'joint':
                fallback = not choices
                if choices:
                    v = max(choices)[-1]
            elif name in NEW:
                v = floor(s[name], negative & opportunity(a, name))
            mask = activate(a, s, cut, name, v, fallback)
            c, _, _, fa, _ = freeze.evaluate(a, mask, rule, ctx, verify=True)
            if name in NEW and (fa-f or c['hits'] < b['hits'] or c['early'] < b['early']
                                or c['raw'] > 104):
                fallback, c = True, b
            rows.append(dict(year=year, rule=rule, model=name, threshold=v,
                             fallback=fallback, **c))
    return rows


def lock(qc, work):
    work.mkdir(parents=True, exist_ok=True)
    data = prepare(signals.segment(qc, 2012, 2025))
    np.savez(work/'data.npz', **data)
    rows = []
    for year in YEARS:
        tr = signals.split(data, 2012, year-1)
        model = train(tr)
        joblib.dump(model, work/f'fit{year}.joblib')
        val = annual(data, year-1)
        rows.extend(lock_year(year, val, predict(val, model)))
        print(year, len(tr['ix']), flush=True)
    with (work/'locked.csv').open('x', newline='') as out:
        pd.DataFrame(rows).to_csv(out, index=False, lineterminator='\n')


if __name__ == '__main__':
    lock(*map(Path, sys.argv[1:]))
