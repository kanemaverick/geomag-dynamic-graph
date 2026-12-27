"""Annual observation blocks and strict as-of alignment on the decision clock."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'jump_followup'))
from policies import prepare, detect, signals, YEARS, predict, activate

CASES = ('dst1', 'rotating', 'wind1', 'station1', 'chain1', 'dst2', 'live', 'outage')
RULES = ('cool3', 'merge24')
OLD = HERE.parent/'jump_followup'/'tables'/'locked.csv'


def save(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator='\n')


def build(qc, extra, work):
    work.mkdir(parents=True, exist_ok=True)
    for year in range(2012, 2026):
        raw = signals.segment(qc if year < 2025 else extra, year, year+1)
        n = len(raw['dst'])
        ids = raw['ix']
        # Never condition a current station or solar-wind measurement on unreceived Dst.
        raw['ix'] = np.arange(59, n-3)
        block = prepare(raw)
        x = np.zeros((n, 43))
        x[raw['ix']] = block['x']
        jumps = detect(ids, block['field'])
        gate = np.zeros(n, bool)
        for j in jumps:
            gate[j:j+3] = True
        data = dict(x=x, dst=raw['dst'], time=raw['time'], events=raw['events'],
                    quiet=signals.quiet(raw['dst']), gate=gate,
                    wind={k: np.nan_to_num(raw[k], nan=v) for k, v in signals.DEFAULT.items()
                          if k != 'dst'})
        joblib.dump(data, work/f'raw{year}.joblib')
    print('Independent annual blocks ready', flush=True)


def align(a, k, d, w, s):
    di, wi, si = k-d, k-w, k-s
    assert min(di.min(), wi.min(), si.min()) >= 59
    history = a['dst'][di[:, None]-np.arange(24)]
    wind = {key: value[wi[:, None]-np.arange(24)] for key, value in a['wind'].items()}
    x = a['x'][si].copy()
    x[:, :25] = signals.sw_linear.features(dict(wind, dst=history))
    x[:, 35:39] = a['x'][wi, 35:39]
    sync = (d == w) & (w == s)
    assert np.array_equal(x[sync], a['x'][di[sync]])
    return history, wind, x


def frame(a, case):
    from asof import ages, first_update
    k = np.arange(59, len(a['dst'])-3)
    d, w, s = ages(k, case)
    lag = np.maximum(np.maximum(d, w), s)
    keep = k-lag >= 59
    k, d, w, s, lag = (col[keep] for col in (k, d, w, s, lag))
    t = k-lag
    history, wind, x = align(a, k, d, w, s)
    ok = a['quiet'][k-d]
    common = a['quiet'][t] & first_update(t)
    gate = a['gate'][k-np.maximum(d, s)]
    events = a['events']
    mark = np.zeros(len(a['dst']), int)
    mark[events] = 1
    count = mark.cumsum()
    stale = count[k] > count[k-d]
    future = mark[k[:, None]+np.arange(1, 4)]
    y = np.where(future.any(1), future.argmax(1), -1)
    assert not (stale & (y >= 0)).any()
    return dict(k=k, issue=k+1, events=events, lag=lag, d=d, w=w, s=s, ok=ok, common=common,
                gate=gate, wait_gate=a['gate'][t], history=history, wind=wind, x=x,
                wait_x=a['x'][t], y=y, stale=stale, wait_stale=count[k] > count[t],
                truth=a['dst'][k], time=a['time'])


if __name__ == '__main__':
    build(*map(Path, sys.argv[1:]))
