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


@pytest.mark.parametrize("folder,primary", [("", "gate_space"), ("phase", "phase_residual"),
                                              ("delayed", "aux_space"), ("pulse", "pulse_space"),
                                              ("temporal", "time_space"), ("offset", "offset_space"),
                                              ("vector", "real_vector"), ("common", "real_full"),
                                              ("basis", "real_rotate"), ("seed", "new_real_rotate"),
                                              ("split", "new_real_split"), ("snapshots", "new_real_weight"),
                                              ("low_rank", "cross_real"), ("excursion", "real_peak"),
                                              ("agreement", "real_joint"),
                                              ("coupling", "real_coupled"),
                                              ("polarity", "real_up"),
                                              ("compression", "real_joint"),
                                              ("exposure", "real_prior"),
                                              ("innovation", "real_innovation"),
                                              ("smoothing", "real_fixed"),
                                              ("hazards", "split_state"),
                                              ("stages", "cover_state"),
                                              ("conditional", "product_state"),
                                              ("ranking", "rank_state")])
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


def test_aux_zero_and_missing():
    from delayed import fit_aux
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1061, 88)).astype('float32')
    y = (rng.random(len(x)) < .1).astype('float32')
    w = 1 + y * 5
    delta = rng.normal(size=len(x))
    delta[::9] = np.nan
    args = (x, y, w)
    expected = fit_gate(*args, x[:31], 17)
    state = torch.get_rng_state()
    for d, weight in [(delta, 0.), (np.ones_like(delta), .2)]:
        actual, _ = fit_aux(*args, d, x[:31], 17, weight)
        if not weight:
            np.testing.assert_array_equal(expected, actual)
        assert torch.equal(state, torch.get_rng_state())
    actual, _ = fit_aux(*args, delta, x[:31], 17)
    assert np.isfinite(actual).all() and not np.array_equal(expected, actual)


def test_delayed_target():
    from delayed import target, normalize
    d = np.array([10., 9., 7., -7., np.nan])
    np.testing.assert_equal(target(d, np.array([2, 3, 4, 5])), [-1., -2., -14., np.nan])
    z, mask, mean, sd = normalize(np.array([1., 3., np.nan]))
    assert mean == 2 and sd == 1 and mask.tolist() == [True, True, False]
    np.testing.assert_equal(z, [-1., 1., 0.])


def test_aux_clock_and_views():
    from delayed import target
    from geo_inputs import pack, VIEWS
    from inputs import quiet
    rng = np.random.default_rng(42)
    n, k = 115, 77
    lat, lon = np.arange(9)*10, np.arange(9)*35
    wind = {key: np.ones(n) for key in ('speed', 'bz', 'pressure', 'density')}
    d = np.full(n, -12.)
    delta = rng.normal(size=(n, 9))

    def make(dst, changes, events):
        a = dict(dst=dst, quiet=quiet(dst), events=np.asarray(events, dtype=int),
                 time=np.arange(n).astype('datetime64[h]'), x=np.zeros((n, 43)),
                 gate=np.zeros(n, bool), wind=wind)
        return pack(a, changes, lat, lon, 2019)

    ref = make(d, delta, [])
    i = np.flatnonzero(ref['issue'] == k+1).item()
    for offset, label in enumerate([-1, 0, 1, 2, -1]):
        alt = d.copy()
        alt[k+offset] = -50
        changed = delta.copy()
        changed[k+1:] += 20
        row = make(alt, changed, [k+offset])
        assert row['issue'][i] == k+1 and row['y'][i] == label
        assert target(alt, row['issue'])[i] == (-38 if offset == 0 else 0)
        for view in VIEWS:
            np.testing.assert_array_equal(row['views'][view][i], ref['views'][view][i])
    d[k-1] = -50
    assert k+1 not in make(d, delta, [k-1])['issue']


def test_aux_interactions():
    from review import interactions
    folder = Path(__file__).parent / 'tables' / 'delayed'
    paired = pd.read_csv(folder/'paired.csv')
    actual = pd.read_csv(folder/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    pd.testing.assert_frame_equal(actual, interactions(paired, draws))
    w = paired[paired.rule == 'cool3'].groupby('model').early.sum()
    for r in actual.query("rule=='cool3' and metric=='early'").itertuples():
        assert r.total == w.aux_space - w.gate_space - w['aux_'+r.reference] + w['gate_'+r.reference]
    diag = pd.read_csv(folder/'mechanisms.csv')
    assert len(diag) == 100 and not diag.duplicated(['year', 'view', 'subset']).any()
    assert diag[['gate_ap', 'aux_ap']].apply(lambda x: x.between(0, 1)).all().all()
    np.testing.assert_allclose(diag.mae, diag.absolute_sum/diag.n)
    np.testing.assert_allclose(diag.persistent_mae, diag.persistent_sum/diag.n)
    assert (diag.n <= np.where(diag.subset == 'all', diag.hours, diag.early_hours)).all()
