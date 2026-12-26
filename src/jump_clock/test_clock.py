"""Synthetic clock checks plus public-table reconciliation without private inputs."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import hazard
import horizon
from interference import blocked
from clock_data import features
from fit_clock import decide, floor, forecast_hours

TABLES = Path(__file__).parent/'tables'


def read(name):
    return pd.read_csv(TABLES/f'{name}.csv')


def test_moving_cutoff():
    dst = np.zeros(80)
    dst[49] = -50
    ix = np.array([24, 25, 42, 43, 45, 46, 48])
    labels = horizon.labels(dst, ix)
    assert labels.tolist() == [0, 24, 7, 6, 4, 3, 1]
    assert horizon.bins(labels).tolist() == [0, 3, 3, 2, 2, 1, 1]
    with pytest.raises(ValueError):
        horizon.labels(dst, [49])


def test_right_censor():
    dst = np.zeros(60)
    dst[39] = -51
    assert horizon.labels(dst, [35, 36]).tolist() == [4, -1]
    dst[54] = np.nan
    assert horizon.labels(dst, 35) == -1


def test_conditional_sets_and_masses():
    sets = list(hazard.risksets([1, 0, 3, 2]))
    assert sets[1][0].tolist() == [1, 2, 3]
    assert sets[2][1].tolist() == [0, 1]
    p = hazard.compose([[.1, .2, .5], [1., .9, .8]])
    np.testing.assert_allclose(p, [[.36, .1, .18, .36], [0, 1, 0, 0]])
    assert forecast_hours(p, [2, 5, 15]).tolist() == [15, 2]
    with pytest.raises(ValueError):
        hazard.compose([[1., np.nan, 0.]])


def test_age_zero_and_latency():
    raw = dict(delta=np.ones((80, 3)), mlat=np.array([20, 45, 60]),
               bz=-np.ones(80), speed=np.full(80, 500.))
    raw['delta'][61:] = 400.
    args = (raw, np.array([59, 59]), np.array([60, 61]), 1,
            np.ones((2, 43)), np.array([12., 12.]))
    df = features(*args)
    assert df.age.tolist() == [0., 1.]
    assert df.low.tolist() == [0., 1.]
    raw['bz'][62:] = -100.
    raw['delta'][61:] = -100.
    pd.testing.assert_frame_equal(df, features(*args))


def test_watch_not_automatic_alert():
    ref = np.array([True, False, False, True])
    p = np.array([[.4, .1, .3, .2], [.7, .1, .1, .1], [.2, .6, .1, .1]])
    mask, watch = decide(ref, np.arange(3), p, 'full', .55, False)
    assert watch.tolist() == [True, True, False]  # 0.20 is inclusive
    assert mask.tolist() == [False, False, True, True]
    assert floor(p, np.array([1, 2, 0])) > .6
    assert floor(p, np.array([1, 2, 3])) > 1
    assert np.array_equal(decide(ref, np.arange(3), p, 'full', .55, True)[0], ref)


def test_blocked_exact_spacing():
    assert blocked([10], [6, 8, 9]) == {10: (8, 6)}
    assert blocked([10], [5, 7, 8]) == {}
    assert blocked([10], [6, 9]) == {}


def test_frozen_hash_and_fallback():
    raw = (TABLES/'locked.csv').read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(raw).hexdigest() == 'f6b677e391c4fc73f02f8c22172d7a90ec07214c548d2f80e4b8529dbad62e3b'
    cuts = read('locked')
    assert len(cuts) == 132 and (cuts.threshold >= .5).all()
    active = cuts[~cuts.fallback]
    assert (active.trial_new_false == 0).all() and (active.trial_early >= 0).all()


def test_heldout_distributions():
    t = read('timing')
    r = read('bands')
    cm = read('confusion')
    for model in t.model.unique():
        tag = 'scope=="2015-24" and stage=="all" and model==@model'
        row = t.query(tag).iloc[0]
        part = r.query(tag)
        mat = cm.query(tag)
        assert row.n == part.positive.sum() == 5557 and row.censored == 18
        assert np.isclose(part.brier.sum(), row.brier)
        assert mat.n.sum() == row.events == 846
        assert np.isclose(np.trace(mat[['short', 'middle', 'far']].values)/846, row.correct_band)
    block = read('blocked')
    assert len(block[block.year < 2025]) == 14


def test_ledgers():
    table, events, false, actions = map(read, ['warnings', 'events', 'false_changes', 'actions'])
    assert len(table) == 528
    for (year, rule, lag), g in table.groupby(['year', 'rule', 'delay']):
        def sub(x):
            return x[(x.year == year) & (x.rule == rule) & (x.delay == lag)]
        e, f, edits = map(sub, (events, false, actions))
        reference = e[e.model == 'previous'].set_index('crossing')
        ref = g[g.model == 'previous'].iloc[0]
        for r in g.itertuples():
            changes = e[e.model == r.model].set_index('crossing')
            lead = reference.lead_h.copy()
            obstruction = reference.blocked.copy()
            lead.update(changes.lead_h)
            obstruction.loc[changes.index] = changes.blocked.to_numpy(dtype=bool)
            assert obstruction.sum() == r.blocked
            assert len(lead) == r.n and (lead < 0).sum() == r.missed == r.n-r.hits
            assert (lead >= 1).sum() == r.early and (lead == 2).sum() == r.two
            diff = f[f.model == r.model].added
            assert diff.sum() == r.new_false and (~diff).sum() == r.gone_false
            assert r.false == ref['false']+r.new_false-r.gone_false == r.g_false+r.other_false
            if r.model not in ('base', 'previous'):
                held = edits[(edits.model == r.model) & (edits.action == 'hold')]
                assert len(held) == r.held and (held.possible_h < 0).sum() == r.held_bad
                assert r.raw == ref.raw+r.added-r.held


def test_protected_comparison():
    table = read('protected')
    sel = table[(table.year < 2025) & (table.delay == 'on_time') & (table.rule == 'cool3')]
    g = sel.groupby('model')[['early', 'hits', 'false']].sum()
    assert g.loc['previous'].tolist() == [61, 127, 99]
    assert g.loc['short_only'].tolist() == [62, 127, 92]
    assert not read('protected_pairs').query('reference=="previous"').passed.any()
