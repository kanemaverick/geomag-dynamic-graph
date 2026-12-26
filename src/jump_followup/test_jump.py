"""Synthetic edge cases and public event-ledger checks. No external files required."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from policies import detect, driver, response, floor, activate
from development import outcomes, recovery, match
from diagnostics import weighted_ap
from follow_audit import audit

TABLES = Path(__file__).parent/'tables'


def read(name):
    return pd.read_csv(TABLES/f'{name}.csv')


def test_jump_dedup_never_uses_future_peak():
    x = np.zeros((30, 11))
    x[:, -1] = np.nan
    x[[1, 2, 24, 25], :7] = 10
    x[2, :7] = 100
    assert detect(np.arange(30), x) == {1: 10, 25: 10}
    x[1, 0] = np.nan
    assert detect(np.arange(30), x) == {2: 100}


def test_crossing_boundary():
    d = np.zeros(74)
    d[49] = -50
    assert audit(d, [25]) == [24]
    assert audit(d, [24]) == [0]
    assert audit(d, [49]) == [0]
    assert outcomes(dict(dst=d, time=np.arange(74), events=[49]), [25, 50]) == {25: 24}
    with pytest.raises(ValueError):
        audit(d, [50])
    d[43] = np.nan
    with pytest.raises(ValueError):
        audit(d, [25])


def test_common_stations():
    x = np.zeros((4, 10))
    x[0] = 20
    x[-1] = -10
    assert recovery(x, 0) == 'recovered'
    x[-1] = -9
    assert recovery(x, 0) == 'unconfirmed'
    x[1, 0] = np.nan
    assert recovery(x, 0) == 'missing'


def test_sc_hour_bins():
    j = np.datetime64('2017-02-01T04')
    assert match([(j+np.timedelta64(119, 'm'), 'SI')], j) == 'SI'
    assert match([(j+np.timedelta64(120, 'm'), 'SI')], j) == 'unmatched'


def test_feature_independence():
    r = np.full((2, 4, 3), np.nan)
    r[1, -2:] = [[10, 12, 20], [-1, -4, 2]]
    np.testing.assert_allclose(response.features(r, [20, 45, 70]), [[0]*4, [10, 12, 11, 1]])
    x = np.full((2, 6), np.nan)
    x[1] = -6
    v = driver.features(x, np.full_like(x, 500), np.abs(x))
    np.testing.assert_allclose(v, [[0]*4, [3, 3, 0, 6]])


def test_overlay():
    a = dict(g=np.array([True, True, True, False]), electric=np.array([2, 3, np.nan, 5]))
    s = dict(base=np.array([0, 0, 0, 1]), joint_jump=np.ones(4))
    assert activate(a, s, .5, 'joint_jump', .99, False).tolist() == [False, True, False, True]
    assert activate(a, s, .5, 'joint_jump', .99, True).tolist() == [False]*3+[True]
    assert floor(np.array([.99]), np.array([True])) > .99


def test_ap_ties_and_repeats():
    y = np.array([0, 1, 1, 0])
    p = np.array([.9, .9, .8, .7])
    w = np.array([[1, 1, 1, 1], [1, 2, 0, 1]])
    np.testing.assert_allclose(weighted_ap(y, p, w),
                               [average_precision_score(y, p, sample_weight=r) for r in w])


def test_lock():
    raw = (TABLES/'locked.csv').read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(raw).hexdigest() == '5d21e329d0c8130b418313aba6113586220092c6ed569b841037c1955d6d3ce0'
    cuts = read('locked')
    assert len(cuts) == 132
    for _, g in cuts.groupby(['year', 'rule']):
        b = g[g.model == 'base'].iloc[0]
        assert b['false'] <= (10 if b.rule == 'cool3' else 5)
        new = g[g.model.isin(['solar', 'joint_jump', 'ungated'])]
        assert (new.threshold >= .99).all() and (new.raw <= 104).all()
        assert (new['false'] <= b['false']).all() and (new.early >= b.early).all()


def test_followup_tables():
    j = read('jumps')
    j = j[j.year < 2025]
    assert len(j) == 271 and (j.offset < 0).sum() == 2
    assert [(j.offset.between(1, h)).sum() for h in (3, 6, 24)] == [4, 26, 64]
    assert (j.recovery == 'recovered').sum() == 51
    s = read('risk_scores')
    s = s[(s.year < 2025) & (s.clock == 'update')]
    assert len(s) == 269 and (s.offset != 1).all()
    assert average_precision_score(s.offset > 0, s.regional) == pytest.approx(.4672075811)


def test_warning_ledgers():
    w, e, f = read('warnings'), read('events'), read('false_changes')
    assert len(w) == 396
    keys = ['year', 'delay', 'rule']
    for k, g in w.groupby(keys):
        def subset(x):
            return x[(x.year == k[0]) & (x.delay == k[1]) & (x.rule == k[2])]
        events, changes = subset(e), subset(f)
        baseline = events[events.model == 'base'].set_index('crossing').lead_h
        ref = g[g.model == 'base'].iloc[0]
        for r in g.itertuples():
            updates = events[events.model == r.model].set_index('crossing')
            lead = baseline.copy()
            assert (baseline.loc[updates.index] == updates.base_h).all()
            lead.update(updates.lead_h)
            assert len(lead) == r.n and (lead >= 1).sum() == r.early
            assert (lead == 2).sum() == r.two and (lead < 0).sum() == r.missed == r.n-r.hits
            assert r.gained == ((lead >= 1) & (baseline < 1)).sum()
            assert r.lost == ((lead < 1) & (baseline >= 1)).sum()
            added = changes[changes.model == r.model].added
            assert r.new_false == added.sum() and r.lost_false == (~added).sum()
            assert r.false == ref['false']+r.new_false-r.lost_false == r.g_false+r.other_false
    p = read('paired')
    assert not p.annual_pass.any()
    u = p[(p.delay == 'on_time') & (p.model == 'ungated')]
    assert (u.gaining == 1).all() and (u.early == 2).all() and (u.new_false == 0).all()
