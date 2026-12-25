"""Tests that only require public tables and synthetic inputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from one_hour import (DEV, FIELDS, canonical, parse, perturb, mask, rank,
                      signal, failure, verdict)
from check_hours import scalar, paired

TABLES = Path(__file__).parent/'tables'


def test_parameters():
    row = [9,1,0,0,0,65,20,0,0,3]
    assert parse(json.dumps([row,[9,1,70,20,-90,65,20,2,70,3]]))==[tuple(row)]
    for wrong in ([True,*row[1:]],row[:-1],[6,0,101,*row[3:]],[*row[:-1],5]):
        assert canonical(wrong) is None
    for invalid in ('{}','1','invalid',json.dumps([row]*13)):
        with pytest.raises(ValueError):
            parse(invalid)
    base = [2,0,0,100,999,101,0,0,0,0]
    assert perturb(base,2,-5)[2]==0 and perturb(base,3,5)[3]==101


def test_thresholds():
    y = np.ones(5,bool)
    n = ~y
    ok = np.array([True,False,True,True,True])
    q = np.array([.50,.90,.50,.70,.65])
    r = np.array([.10,.10,.10,.10,.35])
    m = np.array([-45.,-44.,-40.,-48.,-45.])
    data = n,n,y,y,q,r,m,np.full(5,2.),ok,np.full(5,.70),n
    basic = [0,0,50,35,0,101,0,0,70,0]
    assert mask(data,basic).tolist()==[True,False,True,True,False]
    for cond in (1,2,3,4,5):
        row = basic.copy()
        row[7] = cond
        assert mask(data,row).tolist()==[False,False,False,True,False]
        row[4] = -100
        assert not mask(data,row).any()


def test_no_future_or_wrap():
    rng = np.random.default_rng(42)
    x = [rng.random(120)>.5 for _ in range(4)]
    x += [rng.random(120),rng.random(120),rng.normal(-50,5,120),rng.random(120),
          rng.random(120)>.1,rng.random(120),rng.random(120)>.7]
    for source in range(10):
        for confirm in range(9):
            row = [source,confirm%3,40,65,50,80,10,confirm,30,source%5]
            v = mask(x,row)
            assert np.array_equal(v[:90],mask([a[:90] for a in x],row))
            assert v.tolist()==list(scalar(x,row))


def test_no_trade():
    u = {k:0 for k in FIELDS}
    assert not failure(u)
    assert failure(dict(u,g_false=1,other_false=-2,false=-1))
    v = dict(u,bad=0,jbad=0,gain=3,early=5,stable=3,jh=0,leave=2)
    assert signal(v)
    for k,i in [('jbad',1),('stable',2),('gain',2),('jh',-1),('bad',1),('early',4)]:
        assert not signal({**v,k:i})
    assert rank(v)>rank(dict(v,jbad=1,early=15))


def test_selection():
    frozen = json.loads((TABLES/'frozen.json').read_text())
    g = pd.read_csv(TABLES/'development.csv')
    seen = {}
    for path in TABLES.glob('g*.json'):
        for row in parse(path.read_text()):
            assert row not in seen
            seen[row] = int(path.stem[1:])
    assert len(seen)==frozen['unique']
    assert not g.params.duplicated().any()
    items = []
    for r in g.to_dict('records'):
        row = tuple(map(int,r.pop('params').split()))
        gen = r.pop('gen')
        assert seen[row]==gen
        items.append(dict(gen=gen,params=list(row),scores=r))
    best = max(items,key=lambda i:rank(i['scores']))
    assert frozen['best']==best
    w = pd.read_csv(TABLES/'warnings.csv')
    assert len(w)==66 and not w.duplicated(['year','rule','model']).any()
    assert (w.early<=w.hits).all() and (w.hits+w.missed==w.n).all()
    assert (w.false==w.g_false+w.other_false).all() and (w.false+w.hits==w.issued).all()
    sub = w[(w.rule=='cool3')&w.year.isin(DEV)]
    def annual(model):
        return sub[sub.model==model].set_index('year')[list(FIELDS)]
    d = annual('proposal')-annual('asof')
    j = annual('proposal')-annual('previous')
    s = best['scores']
    assert all(d[k].sum()==s[k] for k in FIELDS)
    assert [j[k].sum() for k in ('early','hits','false')]==[s[k] for k in ('je','jh','jf')]
    assert sum(failure(r) for r in d.to_dict('records'))==s['bad']
    assert (j.false>0).sum()==s['jbad']
    assert d.early.sum()-d.early.max()==s['leave']
    assert isinstance(verdict(w,frozen),bool)
    pd.testing.assert_frame_equal(pd.DataFrame(paired(w)),pd.read_csv(TABLES/'paired.csv'))


def test_partition():
    annual = pd.read_csv(TABLES/'partition.csv').set_index(['year','model']).sort_index()
    w = pd.read_csv(TABLES/'warnings.csv')
    s = w[w.rule=='cool3'].set_index(['year','model']).sort_index()
    assert (annual.sum(axis=1)==s.n).all()
    assert (annual[['early','blocked']]==s[['early','blocked']]).all().all()
    assert (annual>=0).all().all()
