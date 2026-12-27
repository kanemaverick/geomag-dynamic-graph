"""Tests for proposal parsing, issue-time logic and the released batch."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from search import canonical, parse, mask, failure, rank, signal, MAIN, DEV, FIELDS, verdict

TABLES = Path(__file__).parent/'tables'


def test_whitelist():
    a = [6,0,0,5,0,101,0,0]
    assert parse(json.dumps([a,[6,0,90,35,100,101,0,3]])) == [tuple(a)]
    assert canonical([True,*a[1:]]) is None
    assert canonical([0,2,1,1,1,1,1,1]) is None
    with pytest.raises(ValueError):
        parse(json.dumps([a]*13))
    with pytest.raises(ValueError):
        parse('import os')


def test_clocks():
    yes = np.ones(5,bool)
    no = ~yes
    ok = np.array([True,False,True,True,True])
    q = np.array([.50,.90,.50,.70,.65])
    r = np.array([.10,.10,.10,.10,.35])
    level = np.array([-45.,-44.,-40.,-48.,-45.])
    data = no,no,yes,yes,q,r,level,np.full(5,2.),ok
    basic = [0,0,50,35,0,101,0,0]
    assert mask(data,basic).tolist() == [True,False,True,True,False]
    for confirm in [1,2,3,4]:
        assert mask(data,basic[:-1]+[confirm]).tolist() == [False,False,False,True,False]
    assert not mask(data,[0,0,50,35,-100,101,0,1]).any()


def test_no_future():
    rng = np.random.default_rng(42)
    x = [rng.random(120)>.5 for _ in range(4)]
    x += [rng.random(120),rng.random(120),rng.normal(-50,5,120),rng.random(120),np.ones(120,bool)]
    for k in range(5):
        row = [5,2,40,65,50,80,10,k]
        assert np.array_equal(mask(x,row)[:90],mask([v[:90] for v in x],row))


def test_conditions():
    u = {k:0 for k in FIELDS}
    assert not failure(u)
    assert failure(dict(u,g_false=1,other_false=-2,false=-1))
    v = dict(u,bad=0,gain=2,early=3,te=1,th=0,tf=0)
    assert signal([v,v])
    assert not signal([v,dict(v,te=0)])
    assert rank([v,v]) > rank([dict(v,bad=1,early=100),v])


def test_batch():
    captured = json.loads((TABLES/'frozen.json').read_text())
    g = pd.read_csv(TABLES/'development.csv')
    seen = set()
    for path in sorted(TABLES.glob('g*.json')):
        policies = parse(path.read_text())
        assert not seen.intersection(policies)
        seen.update(policies)
    assert len(seen)==captured['unique']
    best = None
    for (gen,params), group in g.groupby(['gen','params'],sort=False):
        assert tuple(map(int,params.split())) in seen
        assert list(group.case) == list(MAIN)
        item = dict(gen=gen,params=list(map(int,params.split())),
                    scores=group.drop(columns=['gen','params','case']).to_dict('records'))
        if best is None or rank(item['scores']) > rank(best['scores']):
            best = item
    assert captured['best']==best
    w = pd.read_csv(TABLES/'warnings.csv')
    assert len(w)==132 and not w.duplicated(['year','case','rule','model']).any()
    assert (w.early<=w.hits).all() and (w.hits+w.missed==w.n).all()
    assert (w.false==w.g_false+w.other_false).all() and (w.false+w.hits==w.issued).all()
    for case,score in zip(MAIN,best['scores']):
        sub = w[(w.case==case)&(w.rule=='cool3')&w.year.isin(DEV)]
        def annual(model):
            return sub[sub.model==model].set_index('year')[list(FIELDS)]
        d = annual('proposal')-annual('asof')
        ref = annual('proposal')-annual('station_three')
        assert all(d[k].sum()==score[k] for k in FIELDS)
        assert [ref[k].sum() for k in ('early','hits','false')] == [score[k] for k in ('te','th','tf')]
        assert sum(failure(r) for r in d.to_dict('records'))==score['bad']
    assert isinstance(verdict(w,captured),bool)
