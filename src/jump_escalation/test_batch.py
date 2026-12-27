"""Run synthetic edge cases and audit public tables without observations."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pytest

import precursors
import bands
from alarm_audit import audit
from escalate import replay
from decisions import hold, raw_mask
from peer_check import multiplicity
from spot import spot

TABLES = Path(__file__).parent/'tables'


def read(k):
    return pd.read_csv(TABLES/f'{k}.csv')


def test_empty_and_missing():
    a = np.full((2, 6), np.nan)
    for stations in (0, 3):
        data = np.full((2, 6, stations), np.nan)
        assert not precursors.features(a, a, a, a, data, np.zeros(stations)).any()


def test_features_sign_and_isolation():
    dst = np.array([[0, 0, 0, -1, -3, -6.]]*2)
    bz = np.array([[0, 0, 0, 0, -4, -4.]]*2)
    pressure = np.array([[1, 1, 1, 1, 6, 2.]]*2)
    f = np.zeros((2, 6, 2))
    f[0, 1, 1] = -3
    f[0, -1, 0] = -4
    f[1] = 100
    out = precursors.features(dst, bz, np.full_like(bz, 500), pressure, f, [25, 70])
    np.testing.assert_allclose(out[0], [2, 1, 2, 1/3, 0, 4, 4, 1, 4, .5])
    assert not out[1, 6:].any()


def test_ordinal_loss():
    p = np.eye(4)
    np.testing.assert_allclose(bands.rps(p, np.arange(4)), 0)
    np.testing.assert_allclose(bands.rps(p[[0, 1, 2]], [1, 0, 1]), [1, 1, 1/3])


def test_redistribute_mass():
    p = np.array([[0, 0, 1., 0], [.2, .4, .2, .2]])
    q = bands.tilt(p, [.4, .6])
    np.testing.assert_allclose(q, [[.2, .2, .4, .2], [.1, .2, .6, .1]])
    np.testing.assert_allclose(bands.blend(p, q).sum(1), 1)
    assert bands.calibration(q, [2, 1])[:, 0].sum() == 2


def test_confirm_resets():
    df = pd.DataFrame(dict(row=[0, 1, 2, 3], j=[30, 30, 30, 54], t=[30, 31, 33, 54]))
    p = np.tile([.5, .15, .2, .15], (4, 1))
    assert hold(df, p, 'confirm').tolist() == [False, True, False, False]
    mask = raw_mask(df, np.array([1, 0, 1, 1], bool), np.ones(4, bool), p, 'low')
    assert mask.tolist() == [False, True, False, False]


def test_upgrade_restarts_cooldown():
    times = [1, 2, 3, 4, 5]
    scores = [(s, .3, .1, True) for s in [.25, .50, .80, .90, .95]]
    assert replay(times, scores, 'joint') == ([1, 5], [2])
    assert replay(times, scores, 'normal') == ([1, 4], [])
    scores[0] = (0., 0., 0., False)
    assert replay(times, scores, 'joint') == ([1, 4], [])


def test_suppressed_does_not_change_previous_score():
    assert spot([1, 2, 3], [.2, None, .5], [True]*3, 'joint') == ([1, 3], [3], [])
    assert spot([1, 2, 3], [.19, .2, .5], [True]*3, 'low') == ([2], [], [1])


def test_one_match_only():
    x = audit([8, 39], [6, 7, 9])
    assert x == dict(lead={8: 2}, early=[8], miss=[39], false=[7, 9])
    with pytest.raises(ValueError):
        audit([8], [7, 7])


def test_lock_hash():
    raw = (TABLES/'locked.csv').read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(raw).hexdigest() == '8faadb3fa8d1cb9c3b588d69dc46336f4be6c2211e6f9ff17a57cbc44a555dc8'
    t = read('locked')
    assert len(t) == 341 and (t[~t.fallback].trial_added_false == 0).all()


def test_risk_sums():
    a = read('risk')
    b = a[(a.scope == '2015-24') & (a.stage == 'all')]
    assert len(b) == 14 and (b.n == 5557).all()
    assert (b.middle_right+b.mid_to_short+b.mid_to_far == 166).all()
    assert (b.any_event == 846).all()
    assert (b.short+b.middle+b.far == b.any_event).all()


def test_ledgers():
    table = read('warnings')
    assert len(table) == 1155
    e, f = read('events'), read('alarms')
    for (year, rule), block in table[table.delay == 'on_time'].groupby(['year', 'rule']):
        event = e[(e.year == year) & (e.rule == rule)]
        alarm = f[(f.year == year) & (f.rule == rule)]
        before = event[event.model == 'previous'].set_index('crossing').lead_h
        ref = block[block.model == 'previous'].iloc[0]
        for r in block.itertuples():
            after = before.copy()
            after.update(event[event.model == r.model].set_index('crossing').lead_h)
            assert len(after) == r.n and (after >= 1).sum() == r.early
            assert (after >= 0).sum() == r.hits == r.n-r.missed
            assert (after == 2).sum() == r.two
            g = alarm[alarm.model == r.model]
            assert g.upgrade.sum() == r.upgrades
            assert (g.upgrade & g['false']).sum() == r.upgrade_false
            assert ref['false']+g['false'].sum()-g.prev_false.sum() == r.false
            assert r.issued == r.hits+r.false
    pd.testing.assert_frame_equal(pd.DataFrame(multiplicity(table)), read('selection'))
