"""Completed-hour inputs. No normalization or imputation using future hours."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sw_linear, sw_boost, station_linear, station_trees

CANDIDATES = (sw_linear, sw_boost, station_linear, station_trees)
DEFAULT = dict(dst=0., bz=0., speed=400., density=5., pressure=2.)


def read(path, first, stop):
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in ('time', 'mlat', 'B', *DEFAULT)}
    grid = np.arange(str(first)+'-01-01', str(stop)+'-01-01', dtype='datetime64[h]')
    if not np.array_equal(a['time'], grid) or a['B'].shape != (len(grid), 68, 3):
        raise ValueError('Unexpected calendar or station shape')
    if not np.isfinite(a['dst']).all():
        raise ValueError('Need a complete Dst series for this protocol')
    return a


def observed(a):
    field = np.hypot(a['B'][:, :, 0], a['B'][:, :, 1])
    delta = pd.DataFrame(field).diff()
    lat = a['mlat']
    m = np.abs(lat)
    group = dict(low=m < 30, mid=(m >= 30) & (m < 60), high=m >= 60,
                 north=lat >= 0, south=lat < 0, common=np.isfinite(m))
    obs = {k: np.nan_to_num(a[k], nan=v) for k, v in DEFAULT.items()}
    for key, keep in group.items():
        obs[key] = delta.loc[:, keep].median(axis=1).fillna(0.).to_numpy()
    obs['q10'], obs['q90'] = delta.quantile([.1, .9], axis=1).fillna(0.).to_numpy()
    count = delta.count(axis=1).to_numpy()
    obs['fracneg'] = (delta < 0).sum(axis=1).to_numpy() / count.clip(min=1)
    obs['active'] = count / 68.
    return obs


def features(model, obs, idx):
    def block(ii):
        window = ii[:, None] - np.arange(24)
        return model.features({k: v[window] for k, v in obs.items()})
    x = np.concatenate([block(idx[i:i+4096]) for i in range(0, len(idx), 4096)])
    assert np.isfinite(x).all() and len(x) == len(idx)
    # A row's features must not change in the presence of unrelated future rows.
    np.testing.assert_allclose(x[[0, -1]], block(idx[[0, -1]]), atol=1e-10)
    return x


def quiet(dst):
    ok = np.isfinite(dst) & (dst > -50)
    return np.r_[np.zeros(23, bool), np.convolve(ok.astype(int), np.ones(24, int), 'valid') == 24]


def period(a, start, stop):
    time, dst = a['time'], a['dst']
    lo, hi = np.searchsorted(time, np.array([str(start), str(stop)], dtype='datetime64[Y]'))
    # Same 60-hour context and 3-hour label margin as the original test rows.
    issue = np.arange(lo+59, hi-3)
    at_risk = quiet(dst)[issue]
    return int(lo), int(hi), issue, at_risk


def fit_models(path, out):
    import joblib
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    a = read(path, 2012, 2025)
    _, hi, issue, risk = period(a, 2012, 2022)
    a = {k: v if k == 'mlat' else v[:hi] for k, v in a.items()}
    idx = issue[risk]
    future = idx[:, None] + np.arange(1, 4)
    assert future.max() < hi
    dst = a['dst']
    crossing = np.r_[False, quiet(dst)[:-1]] & (dst <= -50)
    labels = crossing[future].astype(np.int8)
    assert labels.sum(axis=1).max() <= 1
    obs = observed(a)
    report = dict(train_rows=len(idx), positives_per_horizon=labels.sum(axis=0).tolist(),
                  last_training_label=str(a['time'][future.max()]), features={})
    for module in CANDIDATES:
        name = module.__name__
        x = features(module, obs, idx)
        fitted = module.fit(x, labels)
        dest = out/(name+'.joblib')
        joblib.dump(fitted, dest)
        np.testing.assert_allclose(fitted.predict_proba(x[:100]),
                                   joblib.load(dest).predict_proba(x[:100]))
        report['features'][name] = x.shape[1]
        print('Trained', name, x.shape, flush=True)
    (out/'training.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    import sys
    fit_models(*sys.argv[1:])
