"""Run without the observation archive or fitted models."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pytest
import asof
import gapfill
import dispatch_gate
import check_alarm
from align_data import align
from replay_async import paired

ROOT = Path(__file__).parent/'tables'


def read(name):
    return pd.read_csv(ROOT/(name+'.csv'))


@pytest.mark.parametrize('module', [asof, gapfill, dispatch_gate, check_alarm])
def test_examples(module):
    assert module.self_check()


def test_varying_age():
    age = np.array([0, 1, 2, 3])
    risk = np.array([1., .2, .5, .99])
    y = np.ones(4, bool)
    n = ~y
    assert dispatch_gate.decide(n, y, age, risk, 'veto').tolist() == [True, True, False, False]
    assert dispatch_gate.decide(n, y, age, risk, 'protect').tolist() == [True, False, False, False]
    assert dispatch_gate.decide(y, n, age, risk, 'protect').all()
    with pytest.raises(ValueError):
        dispatch_gate.decide(y, n, age, risk[:-1], 'protect')


def test_hidden_values():
    rng = np.random.default_rng(42)
    a = dict(x=rng.normal(size=(90, 43)), dst=rng.normal(size=90),
             wind={key: rng.normal(size=90) for key in ('bz','pressure','density','speed')})
    args = [np.array([v]) for v in (80, 1, 2, 3)]
    before = align(a, *args)
    a['dst'][80:] = -100.
    for value in a['wind'].values():
        value[79:] = 9999.
    a['x'][78:, 25:35] = -999.
    a['x'][78:, 39:] = -999.
    a['x'][79:, 35:39] = 100.
    after = align(a, *args)
    assert np.array_equal(before[0], after[0])
    assert np.array_equal(before[2], after[2])
    a['dst'][79] -= 1
    assert not np.array_equal(before[2], align(a,*args)[2])


def test_common_clock():
    k = np.arange(10, 18)
    d, w, s = asof.ages(k, 'outage')
    index = k-np.maximum.reduce([d,w,s])
    assert index.tolist() == [10,11,11,11,11,15,16,17]
    assert index[asof.first_update(index)].tolist() == [10,11,15,16,17]


def test_lock():
    raw = (ROOT/'locked.csv').read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(raw).hexdigest() == '3a9dadd24dab3b7a8d6d3aec61a8309dfedd1d6ff94cb3f3b98bc37d784a50c4'
    f = read('locked')
    assert len(f) == 704 and not f.duplicated(['year','case','rule','model']).any()
    assert (f.false <= f.budget).all() and (f.raw_bad <= f.empty_budget).all()
    live = f[~f.fallback]
    assert (live.raw <= 104).all() and (live.trial_early >= 0).all() and (live.trial_hits >= 0).all()
    assert not live[live.model == 'stricter'].trial_new_false.any()


def test_accounting():
    w = read('warnings')
    assert len(w) == 2288 and len(read('folds')) == 88
    assert (w.early <= w.hits).all() and (w.two <= w.early).all()
    assert (w.hits+w.missed == w.n).all() and (w.hits+w.false == w.issued).all()
    assert (w.g_false+w.other_false == w.false).all() and (w.stale <= w.raw_bad).all()
    key = ['case','year','rule']
    base = w[w.model == 'asof'].set_index(key)
    for field, difference in [('early', w.gained-w.lost), ('false', w.new_false-w.gone_false)]:
        assert (w[field].to_numpy()-base[field].reindex(w.set_index(key).index).to_numpy()
                == difference.to_numpy()).all()
    pd.testing.assert_frame_equal(pd.DataFrame(paired(w)), read('paired'))


def test_references():
    prev = read('previous')
    assert len(prev) == 154
    assert not prev[prev.model == 'wait'].iloc[:,5:].to_numpy().any()
    a = read('audits')
    assert len(a) == 112
    k = ['case','year']
    c = read('coverage').set_index(k)
    a = a.set_index(k).loc[c.index]
    assert (c.hours == a.hours).all() and (c.late_crossing == a.hidden).all()
    e = read('gap_error').groupby(['model','case','year']).n.sum()
    for model in ('hold','trend','upstream','ridge'):
        pd.testing.assert_series_equal(e.loc[model].sort_index(),
                                       c.delayed[c.delayed > 0].sort_index(),check_names=False)


def test_peer():
    from paired_review import annual, restore
    from year_review import self_check
    assert self_check()
    w = read('warnings')
    pd.testing.assert_frame_equal(pd.DataFrame(annual(w,read('paired'))), read('review'))
    key = ['case','year','rule','model']
    changes = {tag: (g.added.sum(), (~g.added).sum())
               for tag,g in read('false_changes').groupby(key)}
    counts = pd.DataFrame(restore(read('events'), changes, w.set_index(key)))
    pd.testing.assert_frame_equal(counts, read('restored'))
    assert (counts.restored+counts.extra-counts.lost == counts.early-counts['asof']).all()
