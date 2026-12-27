"""Build the post-jump risk sets using fourth-round inputs and issue times."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import ramp
import latitude
import decay

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'jump_followup'))
from policies import YEARS, annual, signals, prepare, freeze, predict, activate
from development import outcomes, recovery
from warning_eval import save

PREV = Path(__file__).resolve().parents[1]/'jump_followup'/'tables'
COLUMNS = ['amp', 'age', 'dst', 'd1', 'd6', 'electric', 'mean6', 'pressure',
           'rise', 'post', 'low', 'mid', 'high', 'fall', 'ratio', 'accel']


def window(raw, j, t, lag):
    # The latest available station bin is t-lag. Wind is current through t.
    ages = t-lag-j
    assert np.all((ages >= 1) & (ages <= 4))
    k = (t-lag)[:, None]-np.arange(4, -1, -1)
    x, lat = raw['delta'][k], raw['mlat']
    wind_idx = t[:, None]-np.arange(4+lag, -1, -1)
    wind = ramp.features(raw['bz'][wind_idx], raw['speed'][wind_idx], t-j)
    zones = latitude.features(x, lat, ages)
    fall = decay.features(x, lat, ages)
    valid = np.isfinite(x)
    after = np.arange(5) >= 5-ages[:, None]
    common = np.arange(5) >= 4-ages[:, None]
    zone_ok = (valid | ~after[:, :, None]).all(1)
    subset = (valid | ~common[:, :, None]).all(1)
    flag = np.column_stack([
        np.isfinite(raw['bz'][j]+raw['speed'][j]+raw['bz'][t]+raw['speed'][t]),
        zone_ok[:, abs(lat) <= 30].any(1) & zone_ok[:, abs(lat) > 55].any(1),
        subset[:, abs(lat) <= 55].any(1)])
    return wind, zones, fall, flag


def samples(raw, a, year, lag):
    start = np.searchsorted(raw['time'], a['time'][0])
    stamp = np.zeros(len(a['time']), dtype=int)
    for j in a['jumps']:
        stamp[j+lag+1:j+lag+5] = j
    ids = np.flatnonzero(stamp[a['ix']])
    t = a['ix'][ids]
    j = stamp[t]
    assert np.all(t-j > lag)
    wind, zones, fall, flag = window(raw, j+start, t+start, lag)
    old = a['x'][ids]
    amp = np.array([a['jumps'][b] for b in j])
    features = np.c_[amp, t-j-lag, old[:, [0, 4, 6]], wind[:, 0],
                     old[:, 36], old[:, 22], wind[:, 1:], zones, fall]
    assert features.shape == (len(t), len(COLUMNS)) and np.isfinite(features).all()
    df = pd.DataFrame(features, columns=COLUMNS)
    df[['wind_ok', 'lat_ok', 'fall_ok']] = flag
    df['year'], df['j'], df['t'], df['row'] = year, j, t, ids
    df['jump'] = a['time'][j].astype('datetime64[h]').astype(str)
    future = np.isin(t[:, None]+[1, 2, 3], a['events'])
    assert (future.sum(1) <= 1).all()
    df['distance'] = future @ np.arange(1, 4)
    if not lag:
        follow = outcomes(a, a['jumps'])
        df['offset'] = [follow.get(b, -1) for b in j]
        assert ((df.offset <= 0) | (df.offset > df.age)).all()
        df['recovery'] = [recovery(a['field'], b) if follow.get(b) == 0 else 'excluded'
                          for b in j]
    return df


def build(qc, extra, cache, work):
    work.mkdir(parents=True, exist_ok=True)
    assert (cache/'locked.csv').read_bytes().replace(b'\r\n', b'\n') == (
        PREV/'locked.csv').read_bytes().replace(b'\r\n', b'\n')
    for path, first, stop, file in [(qc, 2012, 2025, 'data'), (extra, 2025, 2026, 'extra')]:
        raw = signals.segment(path, first, stop)
        for lag in (0, 1):
            if lag:
                data = prepare(raw, 1)
            else:
                with np.load(cache/f'{file}.npz') as z:
                    data = dict(z)
                assert np.array_equal(data['dst'], raw['dst'])
                assert np.allclose(data['field'], raw['delta'][:, abs(raw['mlat']) <= 55],
                                   equal_nan=True)
            for year in range(first, stop):
                if lag and year < 2015:
                    continue
                a = annual(data, year, lag)
                frame = samples(raw, a, year, lag)
                keep = {k: a[k] for k in ['ix', 'dst', 'time', 'events', 'g', 'x']}
                joblib.dump((frame, keep), work/f'input{year}_{lag}.joblib')
            print(first, stop, lag, flush=True)


if __name__ == '__main__':
    build(*map(Path, sys.argv[1:]))
