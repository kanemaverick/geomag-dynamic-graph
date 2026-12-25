"""Synthetic edge cases and public ledgers. No observation archive needed."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import lookahead
import reasons
import residual_band
import rolling_cap
from check_inputs import verify, contrast
from fit_bands import columns, PRIOR
from policy_bands import combine, select
from replay_bands import paired, TRACK

ROOT = Path(__file__).parent/'tables'


def read(name):
    return pd.read_csv(ROOT/(name+'.csv'))


@pytest.mark.parametrize('module', [lookahead, reasons, residual_band, rolling_cap])
def test_examples(module):
    assert module.self_check()


def test_asymmetric_clocks():
    assert reasons.audit([103], [100,102,103], 'cool3') == ({103:0},{100},{100},{103})
    with pytest.raises(ValueError):
        reasons.audit([103],[100,100],'merge24')
    with pytest.raises(ValueError):
        lookahead.classify([3],[2,1],90)
    assert lookahead.classify([60], [36,37,54,55,57,58,59,60,61], 90).tolist() == [
        5,4,4,3,3,2,1,0,5]


def test_bands():
    for n in (1, 9, 10, 39, 40, 100):
        x = np.arange(1,n+1)
        lo, hi, count = residual_band.bands(-x, np.ones(n), -x, [3], [-40])
        rank = min(n, int(np.ceil(.90*(n+1))))
        assert lo.item() == -40-rank and hi.item() == -40+rank and count.item() == n


def test_isolation():
    x = np.arange(46)[None,:]
    kept = [*range(25),*range(35,39),43,44,45]
    assert columns(x,'wind').tolist() == [kept]
    assert np.array_equal(columns(x,'station'),x)
    base = np.array([True,False,True,False])
    c = np.array([False,True,False,True])
    assert combine(base,c,c,base).tolist() == base.tolist()
    assert combine(base,c,c,c).tolist() == c.tolist()


def test_locks():
    raw = (ROOT/'locked.csv').read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(raw).hexdigest() == 'f1d9be9a807d0d6997e8fa52d38aa1a21ecdb3a1412d744186da0b5dfdf59bae'
    locks = verify(ROOT)
    data = read('validation')
    groups = {key:g for key,g in data.groupby(['case','rule','arm'])}
    for r in locks.itertuples():
        g = groups[r.case,r.rule,r.arm]
        previous = g[g.year < r.year].to_dict('records')
        cut = select(previous,1 if r.model == 'one' else 3,int(r.model == 'reserve'))
        assert r.cut == (-1. if cut is None else cut)
    rows = read('folds')
    assert (rows.near+rows.soon+rows.later == rows.timing).all()
    assert (rows['last'] == rows.year-2).all() and len(rows) == 110


def test_prior():
    w = read('warnings')
    key = ['case','year','rule','model']
    assert len(w) == 2640 and not w.duplicated(key).any()
    assert (w.early <= w.hits).all() and (w.hits+w.missed == w.n).all()
    assert (w.false == w.g_false+w.other_false).all()
    assert (w.soon+w.later+w.none+w.edge == w.raw_bad).all()
    old = pd.read_csv(PRIOR/'tables'/'warnings.csv').set_index(key)
    refs = w[w.model.isin(['asof','guard','veto','station_point'])].copy()
    refs['model'] = refs.model.replace({'station_point':'ridge'})
    cols = ['n','early','hits','raw','false','stale','raw_bad','g_false']
    q = refs.set_index(key)[cols]
    assert len(q) == 440
    pd.testing.assert_frame_equal(q,old.loc[q.index,cols])


def test_events():
    key = ['case','year','rule','model']
    w = read('warnings').set_index(key)
    alarms = {k:(int(g.added.sum()),int((~g.added).sum()))
              for k,g in read('false_changes').groupby(key)}
    for group,g in read('events').groupby(key[:3]):
        ref = g[g.model == 'asof']
        for name in TRACK:
            k = (*group,name)
            r = w.loc[k]
            d = g[g.model == name]
            lead = dict(zip(ref.crossing,ref.lead_h))
            assert set(d.crossing) <= set(lead) and not d.crossing.duplicated().any()
            assert all(lead[row.crossing] == row.asof_h for row in d.itertuples())
            lead.update(dict(zip(d.crossing,d.lead_h)))
            assert len(lead) == r.n and sum(h >= 1 for h in lead.values()) == r.early
            assert sum(h >= 0 for h in lead.values()) == r.hits
            assert (r.new_false,r.gone_false) == alarms.get(k,(0,0))
    losses = read('losses')
    assert (losses.after < losses.before).all()
    assert (losses.suppressed_by_cooldown == (losses.band_pass & losses.above & losses.time_pass)).all()


def test_tables():
    w = read('warnings')
    pd.testing.assert_frame_equal(pd.DataFrame(paired(w)),read('paired'))
    off = read('no_addon')
    assert len(off) == 132 and (off.removed >= 0).all()
    paired_rows = [*contrast(w,'original'), *contrast(off,'no_addon')]
    pd.testing.assert_frame_equal(pd.DataFrame(paired_rows), read('matched'))
    data = read('intervals')
    assert (data.covered <= data.n).all() and (data.width >= 0).all()
    assert (data.time_pass <= data.n).all()
