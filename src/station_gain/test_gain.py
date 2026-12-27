"""Recheck the public tables and timing conventions without observations."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pytest

from models import station_stats, adjacency
from verify import replay
from stage import phase
from drivers import classify
from report import NAMES, PAIRS, GROUPS

TABLES = Path(__file__).parent/'tables'


def read(name):
    return pd.read_csv(TABLES/(name+'.csv'))


def test_freeze():
    raw = (TABLES/'thresholds.csv').read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(raw).hexdigest() == '0f3061e02f5e7198f8c4e2119359b184b8d672114e51ba8ee268734ec56914e8'
    v = pd.concat([read('thresholds'), read('signal')])
    assert len(v) == 48 and (v.n == 21).all() and (v.raw <= 104).all()
    assert (v.false <= v.rule.map({'cool3': 10, 'merge24': 5})).all()
    assert not v.duplicated(['model', 'rule']).any()
    assert set(v.model) == set(read('summary').model)


def test_timing():
    assert replay([30, 55], [28, 52], 'merge24') == ({30: 1}, [])
    assert replay([30, 55], [28, 53], 'merge24') == ({30: 1, 55: 1}, [])
    assert replay([30], [26, 28, 29], 'cool3') == ({30: 0}, [26])
    assert replay([30], [26, 28, 29], 'cool3', 1) == ({30: 2}, [29])
    assert replay([], [1, 3, 5, 6], 'cool3') == ({}, [1, 5])


def test_driver():
    assert classify(10, [(2, 5, 'sheath'), (11, 12, 'stream')]) == 'unknown'
    assert classify(10, [(2, 5.1, 'sheath'), (10.9, 12, 'stream')]) == 'mixed'
    assert classify(10, [(2, 9, 'ejecta')]) == 'icme'


def test_phase():
    x = np.zeros(20)
    x[6] = -10
    x[7] = -25
    assert (phase(x)[:6] == -1).all()
    assert phase(x)[6] == phase(x)[7] == 2
    x[4] = -24
    assert phase(x)[7] == 2
    x[7] = -15
    assert phase(x)[7] == 1
    x[8:] = np.nan
    assert phase(x)[7] == 1 and phase(x)[8] == -1


@pytest.mark.parametrize('mode', ['identity', 'static', 'dynamic'])
def test_edges(mode):
    x = np.tile(np.arange(24.)[:, None], (2, 1, 3))
    x[0, -1, 2] = np.nan
    x[1, :13, 1] = np.nan
    g = np.ones((3, 3))
    z = adjacency(x, g, mode)
    np.testing.assert_allclose(z.sum(2), [[1, 1, 0], [1, 1, 1]])
    assert not z[0, :, 2].any()
    if mode == 'dynamic':
        assert z[1, 0, 1] == 0 and z[0, 0, 1] == .5
    np.testing.assert_allclose(z[:1], adjacency(x[:1], g, mode))


def test_station_trends():
    lat = np.array([-65, -50, 20, 70])
    x = np.tile(np.arange(24.)[:, None], (2, 1, 4))
    x[0, :4] = np.nan
    x[1] = np.nan
    z = station_stats(x, lat)
    np.testing.assert_allclose(z[0, [3, 7]], 1)
    assert (z[1] == 0).all()
    np.testing.assert_allclose(z[:1], station_stats(x[:1], lat))


def test_ledger():
    events = read('events')
    assert not events.duplicated(['period', 'event']).any()
    assert events.groupby('period').size().to_dict() == {'main': 50, 'extra': 32}
    # Independent reference, archived in the previous module.
    old = pd.read_csv(TABLES.parents[1]/'early_alert/tables/episodes.csv')
    assert sorted(events.event) == sorted(old.onset_bin.dropna().unique())
    keys = ['period', 'case', 'rule']
    leads = read('leads').merge(events, on=['period', 'event'], validate='many_to_one')
    assert len(leads) == 492 and len(read('summary')) == 288
    assert not leads.duplicated(keys+['event']).any()
    totals = read('summary').set_index(keys+['model'])
    for k, part in leads.groupby(keys):
        for model in NAMES:
            v = part[model]
            row = totals.loc[(*k, model)]
            assert set(v) <= {-1, 0, 1, 2}
            assert ((v >= 1).sum(), (v == 2).sum(), (v >= 0).sum(), (v < 0).sum()) == (
                row.early, row.two, row.hits, row.missed)
            assert (60*v > part.ssc_gap_min).sum() == row.before_ssc


def test_all_strata():
    keys = ['period', 'case', 'rule']
    meta = read('events')
    ledger = read('leads').merge(meta)
    alarms = read('false_alerts')
    g, p = read('groups'), read('paired')
    assert len(g) == 2970 and len(p) == 3960
    assert set(zip(p.model, p.reference)) == set(PAIRS)
    assert set(g.axis) == set(GROUPS)
    for frame in [ledger, alarms, g, p]:
        frame['year'] = frame['year'].astype(str) if 'year' in frame else ''
        frame['all'] = 'all'
    parts = {k: v for k, v in ledger.groupby(keys)}
    grouped = {k: v for k, v in alarms.groupby(['period', 'rule'])}
    index = keys + ['axis', 'level']
    for k, rows in g.groupby(index):
        axis, level = k[-2:]
        a = parts[k[:3]]
        a = a[a[axis] == level]
        assert len(rows) == len(NAMES) and (rows.n == len(a)).all()
        f = grouped[k[0], k[2]]
        false = f[f[axis] == level].model.value_counts() if k[1] == 'normal' else None
        mat = a[NAMES].to_numpy()
        rows = rows.set_index('model').loc[NAMES]
        np.testing.assert_array_equal(rows.early, (mat >= 1).sum(0))
        np.testing.assert_array_equal(rows.hits, (mat >= 0).sum(0))
        if false is not None:
            np.testing.assert_array_equal(rows.false, false.reindex(NAMES, fill_value=0))
    for k, rows in p.groupby(index):
        a = parts[k[:3]]
        a = a[a[k[-2]] == k[-1]]
        left = a[rows.model].to_numpy() >= 1
        right = a[rows.reference].to_numpy() >= 1
        np.testing.assert_array_equal(rows.gains, (left & ~right).sum(0))
        np.testing.assert_array_equal(rows.losses, (~left & right).sum(0))


def test_station_lag_does_not_change_base_or_read_future():
    from models import design
    rng = np.random.default_rng(42)
    a = dict(mlat=np.array([-75, -55, -10, 10, 50, 75]), ix=np.array([60, 65]),
             delta=rng.normal(size=(90, 6)))
    for k in ['dst', 'bz', 'pressure', 'speed', 'density']:
        a[k] = rng.random(90)
    old = design(a)
    late = design(a, 1)
    np.testing.assert_array_equal(old[0][:, :25], late[0][:, :25])
    for k in a:
        if k not in ('ix', 'mlat'):
            a[k][66:] = -999.
    current = design(a)
    for i in [0, 1]:
        np.testing.assert_array_equal(old[i], current[i])
    for k in old[2]:
        np.testing.assert_array_equal(old[2][k], current[2][k])
    a['delta'][65] = 999.
    delayed = design(a, 1)
    for i in [0, 1]:
        np.testing.assert_array_equal(late[i], delayed[i])
    for k in old[2]:
        np.testing.assert_array_equal(late[2][k], delayed[2][k])


def test_unchanged_control_matches_earlier_replay():
    prior = pd.read_csv(TABLES.parents[1]/'early_alert/tables/test.csv')
    prior = prior[(prior.budget == 5) & (prior.model == 'sw_linear')].copy()
    prior['period'] = prior.period.map({'2023-24': 'main', '2025': 'extra'})
    cur = read('summary')
    cur = cur[(cur.model == 'lr_base') & (cur.case == 'normal')]
    cols = ['raw', 'early', 'hits', 'missed', 'two', 'false']
    def ordered(d):
        return d.set_index(['period', 'rule'])[cols].sort_index()
    pd.testing.assert_frame_equal(ordered(cur), ordered(prior))
