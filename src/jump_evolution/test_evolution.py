"""Synthetic edge cases and public ledgers, independent of the private cache."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from cohort import ramp, latitude, decay, window
from fit_evolution import overlay, extra, fit

TABLES = Path(__file__).parent/'tables'


def read(name):
    return pd.read_csv(TABLES/f'{name}.csv')


def test_driver_pair():
    x = np.array([[10, 10, -2, -3, -6], [1, 1, np.nan, -3, -6]])
    out = ramp.features(x, np.full_like(x, 500.), np.array([2, 2]))
    np.testing.assert_allclose(out, [[3, 2, 2.25], [3, 0, 2.25]])


def test_latitude_common_and_boundary():
    x = np.zeros((1, 5, 5))
    x[0, -2:] = [[-1, 9, np.nan, 2, 4], [-3, 1, 3, 4, 6]]
    z = latitude.features(x, [30, 55, -29, -60, 75], np.array([2]))
    np.testing.assert_allclose(z, [[-2, 5, 4]])


def test_fall_sign_and_denominator():
    x = np.zeros((1, 5, 4))
    x[0, -3:] = [[-2, 20, np.nan, 100], [-2, -6, 70, 5], [-4, -8, 70, 1]]
    np.testing.assert_allclose(decay.features(x, [5, 55, 22, 56], [2]), [[5, 10/9, 2]])
    assert not decay.features(x, [60]*4, [2]).any()


def test_no_future_and_one_hour_late():
    z = dict(bz=-np.arange(12.), speed=np.ones(12)*500, mlat=np.array([20, 40, 60]),
             delta=np.ones((12, 3)))
    j, t = np.array([3]), np.array([8])
    z['delta'][8:] = 9999
    vals = window(z, j, t, 1)
    np.testing.assert_allclose(vals[0], [[4, 2.5, 3]])
    np.testing.assert_allclose(vals[1], [[1, 1, 1]])
    z['bz'][9:] = 100
    z['delta'][9:] = -1
    for lhs, rhs in zip(vals, window(z, j, t, 1)):
        np.testing.assert_array_equal(lhs, rhs)


def test_overlays_preserve_reference():
    df = pd.DataFrame(dict(row=[1, 3]))
    ref = np.array([True, False, False, False])
    risk, ok = extra('protected', df, {'full': np.ones(2)}, np.array([0, 1, 0, 0], bool))
    assert overlay(ref, df, risk, ok, .5).tolist() == [True, True, False, False]
    assert overlay(ref, df, risk, ok, np.nextafter(1., np.inf)).tolist() == ref.tolist()
    assert fit(pd.DataFrame(dict(distance=[0, 0]))) == .25


def test_cut_hash():
    raw = (TABLES/'locked.csv').read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(raw).hexdigest() == '4b682a0baf53c88ee2cecb715c2fe411a51fb7d3f03f3389df2adc958dc390da'
    cuts = read('locked')
    assert len(cuts) == 154
    assert (cuts.raw <= 104).all() and (cuts.threshold > 0).all()


def test_rebuild_joint_flags():
    df = read('events_flags')
    check = read('joint_check')
    for r in check[check.rule == 'cool3'].itertuples():
        flag = df[f'age{r.age}'].fillna('---')
        g = df[(df.year == r.year) & (flag.str[0] == 'y') & (flag.str[2] == 'y')]
        assert len(g) == r.signals
        assert (g.offset >= 0).sum() == r.complete
        assert (g.offset > 0).sum() == r.positive
        assert (g.offset-r.age).between(2, 3).sum() == r.timely
    q = check[(check.year < 2025) & (check.rule == 'cool3') & (check.age == 4)]
    assert q[['signals', 'complete', 'positive', 'timely', 'added', 'd_false']].sum().tolist() == [
        12, 11, 11, 5, 4, 3]


def test_survivors_and_annual_totals():
    rates = read('rates')
    g = rates[(rates.scope == '2015-24') & (rates.group == 'all')]
    assert g.n.tolist() == [269, 267, 265, 257]
    assert g.positive.tolist() == [64, 62, 60, 52]
    assert (g.recovered == 51).all()
    assert not read('paired').passed.any()
    c = read('conservative')
    assert c[c.year < 2025].added.sum() == 0


def test_replay_differences():
    w, e, f = read('warnings'), read('events'), read('false_changes')
    assert len(w) == 594
    keys = ['year', 'rule', 'delay']
    for (year, rule, delay), rows in w.groupby(keys):
        def sub(x):
            return x[(x.year == year) & (x.rule == rule) & (x.delay == delay)]
        events, false = sub(e), sub(f)
        prev = events[events.model == 'previous'].set_index('crossing').lead_h
        ref = rows[rows.model == 'previous'].iloc[0]
        for r in rows.itertuples():
            changes = events[events.model == r.model].set_index('crossing')
            lead = prev.copy()
            assert (prev.loc[changes.index] == changes.prev_h).all()
            lead.update(changes.lead_h)
            assert len(lead) == r.n and (lead < 0).sum() == r.missed == r.n-r.hits
            assert (lead >= 1).sum() == r.early and (lead == 2).sum() == r.two
            assert ((lead >= 1) & (prev < 1)).sum() == r.gained
            assert ((lead < 1) & (prev >= 1)).sum() == r.lost
            flags = false[false.model == r.model].added
            assert flags.sum() == r.new_false and (~flags).sum() == r.gone_false
            assert r.false == ref['false']+r.new_false-r.gone_false == r.g_false+r.other_false
