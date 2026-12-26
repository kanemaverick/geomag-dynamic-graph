import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from geo_inputs import spatial, scramble, scales, station_delta, frame
from dual import fit_gate
from experiment import choose, metrics
from review import select, score, clock


def test_causal_station():
    rng = np.random.default_rng(42)
    field = rng.normal(size=(48, 9, 3))
    field[15:17, 0] = np.nan
    lat = np.arange(9)*10
    lon = np.arange(9)*35
    time = np.arange(48).astype('datetime64[h]')
    d = station_delta(field)
    assert np.isnan(d[15:18, 0]).all()
    full = spatial(d, lat, lon, time)
    assert full.shape == (48, 21) and np.isfinite(full).all()
    assert not full[0].any()
    for stop in (16, 17, 18, 29):
        small = station_delta(field[:stop])
        a = spatial(small, lat, lon, time[:stop])
        np.testing.assert_allclose(scales(a, np.array([stop-1])), scales(full, np.array([stop-1])))
        np.testing.assert_array_equal(scramble(d, 9)[:stop], scramble(small, 9))


def test_permutation_and_common():
    x = np.arange(36.).reshape(4, 9)
    x[1, 2:6] = np.nan
    neg = scramble(x, 2)
    assert np.array_equal(np.isnan(x), np.isnan(neg))
    np.testing.assert_array_equal(np.sort(x), np.sort(neg))
    t = np.arange(4).astype('datetime64[h]')
    z = spatial(np.ones_like(x), np.arange(9)*10, np.arange(9)*30, t)
    assert not z[:, [7, 8, 13, 14, 19, 20]].any()


def test_visible_cutoff():
    dst = np.full(120, -20.)
    dst[72:76] = -60
    def make(d):
        from inputs import quiet
        a = dict(dst=d, quiet=quiet(d), events=np.array([72]), time=np.arange(len(d)),
                 x=np.zeros((len(d), 43)), gate=np.zeros(len(d), bool),
                 wind={k: np.ones(len(d)) for k in ('speed', 'bz', 'pressure', 'density')})
        f = frame(a, 'dst1')
        idx, events = clock(a)
        np.testing.assert_array_equal(idx, f['issue'][f['ok']])
        assert events == [72]
        return f
    f = make(dst)
    assert f['y'][9:13].tolist() == [2, 1, 0, -1]
    assert f['ok'][12] and not f['ok'][13]
    alt = dst.copy()
    alt[72] = -125
    changed = make(alt)
    np.testing.assert_array_equal(changed['x'][:13], f['x'][:13])
    assert changed['history'][12, 0] == -20


def test_locks_and_chains():
    f = dict(issue=np.arange(61, 321), events=np.array([71, 100, 145, 275]),
             gate=np.zeros(260, bool))
    for seed in range(4):
        scores = np.random.default_rng(seed).random(260).round(2)
        t, val = choose(f, scores)
        assert t == select(f['issue'], f['events'], scores)[-1]
        assert val['false'] <= 10 and val['raw'] <= 104
        for rule in ('cool3', 'merge24'):
            a = metrics(f, scores >= t, rule)
            lead, fa = score(f['issue'][scores >= t], f['events'], rule)
            assert a['false'] == len(fa) and a['hits'] == len(lead)
    assert score([68, 70, 71], [71], 'cool3') == ({71: 0}, {68})
    assert score([68, 70, 71], [71], 'merge24') == ({71: 1}, set())


def test_seeded_network():
    torch.set_num_threads(1)
    rng = np.random.default_rng(91)
    x = rng.normal(size=(256, 88)).astype('float32')
    y = (rng.random(256) < .1).astype('float32')
    run = lambda: fit_gate(x, y, np.ones_like(y), x[:11], 29)
    np.testing.assert_array_equal(run(), run())


@pytest.mark.parametrize("folder,primary", [("", "gate_space"), ("phase", "phase_residual")])
def test_archive(folder, primary):
    tables = Path(__file__).parent / 'tables' / folder
    a = pd.read_csv(tables / 'annual.csv')
    assert len(a) == 200 and not a.duplicated(['year', 'rule', 'model']).any()
    assert a.val_false.max() <= 10 and a.val_raw.max() <= 104
    assert (a.n == a.hits + a.missed).all()
    assert (a.false == a.g_false + a.other_false).all()
    assert (a.early <= a.hits).all() and (a.two <= a.early).all()
    paired = pd.read_csv(tables / 'paired.csv')
    assert len(paired) == 240
    joined = a.merge(paired, on=['year', 'rule', 'model'], validate='one_to_one')
    for key in ('early', 'hits', 'false'):
        assert (joined[key+'_x'] == joined[key+'_y']).all()
    changes = pd.read_csv(tables / 'changes.csv')
    diffs = pd.read_csv(tables / 'false_changes.csv')
    for rule in ('cool3', 'merge24'):
        for year in range(2015, 2025):
            yearly = paired[(paired.rule == rule) & (paired.year == year)].set_index('model')
            events = changes[(changes.rule == rule) & (changes.year == year)]
            alerts = diffs[(diffs.rule == rule) & (diffs.year == year)]
            for name in yearly.index:
                assert yearly.loc[name, 'gained'] == ((events[name] > 0) & (events.J <= 0)).sum()
                assert yearly.loc[name, 'lost'] == ((events[name] <= 0) & (events.J > 0)).sum()
            assert alerts[primary].sum() == yearly.loc[primary, 'new_false']
            assert alerts.J.sum() == yearly.loc[primary, 'gone_false']

def test_response_fitted_on_past_only():
    from phase import residuals, features, forcing
    rng = np.random.default_rng(42)
    n = 140
    obs = rng.normal(size=(n, 9))
    obs[3:9, 0] = np.nan
    lat = np.arange(9)*10
    times = np.arange(n).astype('datetime64[h]')
    wind = {key: rng.normal(size=n) for key in ('density', 'speed', 'bz', 'pressure')}
    u, a = forcing(wind, times, lat)
    d = dict(delta=obs, wind=u, angle=a)
    changed = dict(d, delta=obs+5., wind=u+10.)
    f1 = residuals([d, d, d], 1)
    f2 = residuals([d, d, changed], 1)
    np.testing.assert_array_equal(f1[0], f2[0])
    np.testing.assert_array_equal(f1[1], f2[1])
    assert np.isnan(f1[1][3:9, 0]).all()
    full = features(f1[1], lat)[1]
    short = features(f1[1][:20], lat)[1]
    np.testing.assert_allclose(full[:20], short)
    assert np.isfinite(full).all()


def test_exclusive_classes():
    from phase import phase_fit
    torch.set_num_threads(1)
    rng = np.random.default_rng(23)
    x = rng.normal(size=(100, 88)).astype('float32')
    labels = np.tile(np.arange(4), 25).astype('int64')
    values = phase_fit(x, labels, np.ones(100, 'float32'), x[:5], 17)
    assert values.shape == (5,) and (values >= 0).all() and (values <= 1).all()
