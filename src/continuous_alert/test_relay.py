from types import SimpleNamespace
import numpy as np
import pytest
from relay import canonical, parse, mask, expand, perturb
from verify_relay import scalar


def test_limits():
    row = [0,2,101,0,1,1,980,15,0,999,970]
    assert canonical(row)==tuple(row)
    assert canonical([True,*row[1:]]) is None
    assert canonical([1,*row[1:]]) is None
    assert perturb(row,6,10)[6]==990
    assert parse(str([row[1:],row[1:]]),0)==[tuple(row)]
    with pytest.raises(ValueError):
        parse('{}',1)


def test_decision():
    rng = np.random.default_rng(42)
    raw = [rng.random(120)>.6 for _ in range(4)]
    raw += [rng.random(120),rng.random(120),rng.normal(-50,5,120),rng.random(120),
            rng.random(120)>.1,rng.random(120),rng.random(120)>.7,rng.random(120)>.6]
    data = (*raw,[rng.random(120)*1000 for _ in range(6)])
    for i in range(6):
        for j in range(6):
            for h in range(5):
                row = [i,j%4,60,30,h,j,450,50,20,100,60]
                assert mask(data,row).tolist()==list(scalar(data,row))


def test_evidence_timing():
    rng = np.random.default_rng(37)
    v = rng.random(40)
    v[2:5] = [.2,.7,.90]
    ok = np.ones(40,bool)
    ok[2] = False
    def series(n):
        wind = dict(bz=np.full((n,24),-2.),speed=np.full((n,24),500.))
        wind['bz'][0,0] = -4
        f = SimpleNamespace(p={'direct25':v[:n]},f={'wind':wind,'x':np.ones((n,43))})
        return expand(f,(ok[:n],v[:n],ok[:n]),ok[:n])[-1]
    full = series(40)
    assert full[1][0]==10 and full[4][3]==-np.inf and full[4][4]==pytest.approx(200)
    for left,right in zip(series(24),full):
        np.testing.assert_array_equal(left,right[:24])


def test_first_freeze():
    import json
    from audit_first import BATCH
    from relay import rank, signal, verdict
    import pandas as pd
    locked = json.loads((BATCH/'frozen.json').read_text())
    lines = (BATCH.parent/'development.jsonl').read_text().splitlines()
    assert locked['through']==46 and len(lines)>=46
    records = []
    for i, line in enumerate(lines[:46],1):
        gen = json.loads(line)
        for row in gen['rows']:
            assert row['gen']==i and canonical(row['params'])[0]==gen['family']
            records.append(row)
    assert len(records)==len({tuple(r['params']) for r in records})==locked['unique']==540
    best = max(records,key=lambda r:rank(r['scores']))
    assert best==locked['best'] and not signal(best['scores'])
    table = pd.read_csv(BATCH/'warnings.csv')
    assert not verdict(table,locked)
    assert len(table)==66 and (table.n==table.hits+table.missed).all()
    assert (table.false==table.g_false+table.other_false).all()
    assert (table.false==table.issued-table.hits).all()


def test_first_audit():
    from audit_first import BATCH, paired
    import pandas as pd
    table = pd.read_csv(BATCH/'ablation.csv')
    assert len(table)==154 and not table.duplicated(['year','rule','model']).any()
    pd.testing.assert_frame_equal(pd.DataFrame(paired(table)),pd.read_csv(BATCH/'paired.csv'))
    history = table[(table.rule=='cool3') & (table.year<2025)]
    def select(model):
        return history[history.model==model].set_index('year')
    w = select('proposal')
    assert (w.false<=select('previous').false).all()
    assert (w.new_false_k+w.gone_false_k).sum()==0
    assert (w.early-select('K').early).sum()==3
    assert (w.early-select('add').early).loc[2024]==1
    assert (w.early-select('protect').early).loc[2022:2024].sum()==0
    assert (select('no_drop_filter').false-w.false).sum()==6
    changes = pd.read_csv(BATCH/'ablation_events.csv')
    assert (changes.rule=='cool3').sum()==4
    for rule in ('cool3','merge24'):
        diff = changes[changes.rule==rule]
        for name in ('K','protect','add','proposal'):
            g = table[(table.rule==rule)&(table.year<2025)]
            assert (diff[name]>0).sum()-(diff.K>0).sum()==(
                g[g.model==name].early.sum()-g[g.model=='K'].early.sum())
