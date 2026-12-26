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
    data = (*raw,[rng.uniform(-1,hi,120) for hi in (1000,60,30,30,1000,1000,2,2)] + [rng.random(120)>.2])
    for i in range(6):
        for j in range(21):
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
        f = SimpleNamespace(p={'direct25':v[:n]},f={'wind':wind,'x':np.ones((n,43)), 'issue':np.arange(n), 'time':np.arange(n).astype('datetime64[h]')})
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


@pytest.mark.parametrize('num,through,count,delta,excess', [
    (2, 71, 839, (7, 2, -1), {2024: 2}),
    (3, 72, 851, (9, 2, -3), {2024: 2}),
    (4, 74, 875, (8, 2, 8), {2022: 1, 2023: 1, 2024: 7}),
])
def test_wind_review(num, through, count, delta, excess):
    import json
    import pandas as pd
    from audit_wind import TABLES, paired
    from relay import rank, signal, verdict
    d = TABLES / f'b{num:04d}'
    frozen = json.loads((d / 'frozen.json').read_text())
    lines = (TABLES / 'development.jsonl').read_text().splitlines()[:through]
    records = [r for line in lines for r in json.loads(line)['rows']]
    assert len(lines) == frozen['through'] == through
    assert len(records) == len({canonical(r['params']) for r in records}) == count == frozen['unique']
    assert sum(r['scores'] is None for r in records) == 3
    best = max((r for r in records if r['scores']), key=lambda r: rank(r['scores']))
    assert best == frozen['best'] and signal(best['scores'])
    w = pd.read_csv(d / 'warnings.csv')
    assert not verdict(w, frozen)
    assert (w.false == w.g_false + w.other_false).all() and (w.n == w.hits + w.missed).all()
    table = pd.read_csv(d / 'ablation.csv')
    assert len(table) == 154 and not table.duplicated(['year', 'rule', 'model']).any()
    pd.testing.assert_frame_equal(pd.DataFrame(paired(table)), pd.read_csv(d / 'paired.csv'))
    history = table[(table.rule == 'cool3') & (table.year < 2025)]

    def select(model):
        return history[history.model == model].set_index('year')

    c = select('proposal')
    diff = c.select_dtypes('number') - select('previous').select_dtypes('number')
    assert tuple(diff[['early', 'hits', 'false']].sum()) == delta
    assert diff[diff.false > 0].false.to_dict() == excess
    assert (c.false - select('K').false == c.new_false_k - c.gone_false_k).all()
    assert (c.early - select('add').early).sum() == 1
    assert (select('protect').false == select('K').false).all()
    events = pd.read_csv(d / 'ablation_events.csv')
    for rule in ('cool3', 'merge24'):
        for year in range(2015, 2026):
            changes = events[(events.rule == rule) & (events.year == year)]
            g = table[(table.rule == rule) & (table.year == year)].set_index('model')
            for label in ('protect', 'add', 'proposal'):
                for cutoff, key in ((0, 'hits'), (1, 'early'), (2, 'two')):
                    assert ((changes[label] >= cutoff).sum() - (changes.K >= cutoff).sum()
                            == g.loc[label, key] - g.loc['K', key])


def test_conditional_sources():
    # Prior wind, low latitudes, cross latitude, strong acceleration, supported fallback.
    off = np.zeros(8, dtype=bool)
    on = ~off
    a = off.copy()
    a[-1] = True
    ok = on.copy()
    ok[-2] = False
    zero = off.astype(float)
    one = on.astype(float)
    delta = np.array([0, 0, 0, 25, 0, 0, 30, 30])
    low = np.array([0, 10, 0, 0, 20, 19, 20, 20])
    cross = np.array([0, 0, 10, 0, 0, 20, 20, 20])
    prior = np.array([1, 0, 0, 0, 0, 0, 1, 1])
    now = np.array([0, 0, 0, 0, 1, .99, 2, 2])
    evidence = (one, delta, low, cross, zero, zero, prior, now)
    data = (a, off, off, off, one, zero, zero, one, ok, one, off, off, evidence)
    for source, expected in enumerate(([0], [1, 4, 5], [2, 5], [0, 1, 2, 4, 5], [3, 4]), 6):
        row = [0, 2, 101, 0, 0, source, 500, 20, 0, 0, 1]
        assert canonical(row) == tuple(row)
        assert np.flatnonzero(mask(data, row)).tolist() == expected
        assert list(scalar(data, row)) == mask(data, row).tolist()
    row[5] = 21
    assert canonical(row) is None


def test_source_wind_clock():
    active = np.ones(3, dtype=bool)
    wind = dict(bz=np.array([[-3., -2., 4.], [1., -3., -2.], [-5., 1., -3.]]),
                speed=np.full((3, 3), 500.))
    fold = SimpleNamespace(p={'direct25': active}, f={'wind': wind, 'x': np.zeros((3, 43)),
                           'issue': np.arange(3), 'time': np.array([0, 1, 3], dtype='datetime64[h]')})
    evidence = expand(fold, (active, active.astype(float), active), active)[-1]
    np.testing.assert_array_equal(evidence[8], [False, True, False])
    np.testing.assert_array_equal(evidence[6], [1., 1.5, 0.])
    np.testing.assert_array_equal(evidence[7], [1.5, 0., 2.5])
    np.testing.assert_array_equal(evidence[1], [10., -12.5, 17.5])


def test_repeat_freeze():
    import json
    from audit_wind import TABLES
    from relay import rank
    g = [json.loads(line) for line in (TABLES / 'development.jsonl').read_text().splitlines()[:118]]
    prior, repeated = (json.loads((TABLES / name / 'frozen.json').read_text())
                       for name in ('b0004', 'b0005'))
    assert prior['through'] + 1 == repeated['first'] == 75
    assert repeated['through'] == len(g) == 118 and not repeated['new']
    assert repeated['best'] == prior['best']
    records = [r for gen in g for r in gen['rows']]
    assert len(records) == len({tuple(r['params']) for r in records}) == repeated['unique'] == 1394
    assert all(r['params'][5] < 6 for r in records)
    key = lambda r: rank(r['scores'])
    assert max((r for r in records if r['scores']), key=key) == prior['best']
    block = [r for r in records if r['gen'] >= 75]
    valid = [r for r in block if r['scores']]
    eligible = [r for r in valid if not r['scores']['bad'] and not r['scores']['jbad']]
    assert (len(block), len(valid), len(eligible)) == (519, 516, 318)
    assert sum(key(r) == key(prior['best']) for r in valid) == 2
    for family, count in enumerate([38, 46, 108, 69, 42, 15]):
        assert sum(r['params'][0] == family for r in eligible) == count
    assert not (TABLES / 'b0005' / 'warnings.csv').exists()

def test_sixth_matched_sources():
    import json
    from collections import defaultdict
    from audit_wind import TABLES
    from relay import rank
    repeated = json.loads((TABLES / 'b0006' / 'frozen.json').read_text())
    prior = json.loads((TABLES / 'b0004' / 'frozen.json').read_text())
    assert not repeated['new'] and repeated['best'] == prior['best']
    assert (repeated['first'], repeated['through'], repeated['unique']) == (119, 154, 1823)
    lines = (TABLES / 'development.jsonl').read_text().splitlines()[118:154]
    groups = defaultdict(dict)
    passed = ties = paired = 0

    def eligible(s):
        return s['bad'] == s['jbad'] == 0

    for gen, line in enumerate(lines, 119):
        for r in json.loads(line)['rows']:
            p, s = r['params'], r['scores']
            key = (gen, *p[:5], *p[6:])
            assert s and p[5] not in groups[key]
            groups[key][p[5]] = s
            passed += eligible(s)
            ties += rank(s) == rank(prior['best']['scores'])
            assert rank(s) <= rank(prior['best']['scores'])
    assert len(groups) == 72 and sum(map(len, groups.values())) == 429
    assert (passed, ties) == (201, 3)
    ids = (1, 6, 7, 8, 9, 10)
    complete = [g for g in groups.values() if set(g) == set(ids)]
    assert len(complete) == 69
    assert [sum(eligible(g[i]) for g in complete) for i in ids] == [29, 35, 35, 31, 29, 37]
    assert all(eligible(g[i]) for g in complete if eligible(g[1]) for i in ids)
    assert [sum(g[i]['early'] >= g[1]['early'] and g[i]['false'] < g[1]['false']
                for g in complete) for i in ids] == [0, 7, 6, 7, 21, 24]
    for gen in range(148, 155):
        x, y = [k for k in groups if k[0] == gen]
        assert [i for i in range(len(x)) if x[i] != y[i]] in ([3], [4])
        for i in groups[x].keys() & groups[y].keys():
            paired += 1
            for metric in ('early', 'hits', 'false', 'raw_bad', 'bad', 'jbad'):
                assert groups[x][i][metric] == groups[y][i][metric]
    assert paired == 41

@pytest.mark.parametrize("source", [11, 12, 13])
def test_one_tick_hold(source):
    n = 20
    zero = np.zeros(n)
    one = np.ones(n)
    off = zero.astype(bool)
    ok, adjacent, gate, a, k = [off.copy() for _ in range(5)]
    ok[:] = adjacent[:] = True
    adjacent[[0, 3]] = False
    ok[5] = False
    gate[6] = a[9] = k[16] = True
    q, risk, v, center = [x.copy() for x in (one*.3, zero, one, zero)]
    q[7] = .5
    q[11] = .2
    risk[13] = .2
    v[15] = .49
    center[19] = -50
    score = zero.copy()
    score[::2] = 900
    score[7] = 900
    evidence = (score, one*30, one*10, zero, zero, zero, zero, zero, adjacent)
    data = (a, off, off, off, q, risk, center, one, ok, v, gate, k, evidence)
    row = [0, 2, 101, 0, 0, source, 500, 20, 0, 0, 800]
    for code, expected in ((source, [1, 6, 7, 16]), (source+3, [6, 7, 16]),
                           ({11: 1, 12: 7, 13: 10}[source],
                            [0, 2, 4, 6, 7, 8, 10, 12, 14, 16, 18])):
        row[5] = code
        assert canonical(row) == tuple(row)
        active = mask(data, row)
        assert np.flatnonzero(active).tolist() == expected
        assert list(scalar(data, row)) == active.tolist()
        for stop in (1, 2, 7, 11, 19):
            short = (*[s[:stop] for s in data[:-1]], tuple(x[:stop] for x in evidence))
            np.testing.assert_array_equal(mask(short, row), active[:stop])

def test_seventh_delay_pairs():
    import json
    from collections import defaultdict, Counter
    from audit_wind import TABLES
    from relay import rank
    prior, frozen = (json.loads((TABLES / name / 'frozen.json').read_text())
                     for name in ('b0004', 'b0007'))
    assert not frozen['new'] and frozen['best'] == prior['best']
    assert (frozen['first'], frozen['through'], frozen['unique']) == (155, 199, 2360)
    lines = (TABLES / 'development.jsonl').read_text().splitlines()[154:199]
    groups = defaultdict(dict)
    modes = ((1, 11, 14), (7, 12, 15), (10, 13, 16))
    total = valid = passed = 0

    def eligible(s):
        return s['bad'] == s['jbad'] == 0

    for gen, line in enumerate(lines, 155):
        for r in json.loads(line)['rows']:
            p, s = r['params'], r['scores']
            total += 1
            if s:
                valid += 1
                passed += eligible(s)
                assert rank(s) < rank(frozen['best']['scores'])
            if gen < 157:
                assert p[5] <= 10
                continue
            triple = next(t for t in modes if p[5] in t)
            key = (gen, *p[:5], triple[0], *p[6:])
            index = triple.index(p[5])
            assert index not in groups[key]
            groups[key][index] = s
    assert (total, valid, passed) == (537, 536, 210)
    assert len(groups) == 171 and all(len(g) == 3 for g in groups.values())
    assert [k[0] for k, g in groups.items() if not all(g.values())] == [188]
    complete = [g for g in groups.values() if all(g.values())]
    assert Counter(tuple(eligible(g[i]) for i in range(3)) for g in complete) == {
        (False, False, False): 104, (True, True, True): 60, (False, False, True): 6}

    def changes(i, j):
        return [sum((g[i][metric] - g[j][metric]) * sign > 0 for g in complete)
                for metric in ('early', 'hits', 'false', 'raw_bad') for sign in (1, -1)]

    assert changes(1, 0) == [3, 51, 1, 59, 0, 114, 0, 119]
    assert changes(1, 2) == [12, 7, 11, 0, 46, 0, 46, 0]
    assert changes(2, 0) == [3, 51, 1, 59, 0, 122, 0, 125]
    for g in complete:
        if eligible(g[1]):
            assert g[1]['early'] <= min(g[0]['early'], g[2]['early'])

def test_immediate_confirmation():
    n = 14
    off = np.zeros(n, dtype=bool)
    zero, one = np.zeros(n), np.ones(n)
    ok, adjacent = ~off, ~off
    ok[7] = False
    adjacent[[0, 5]] = False
    q, gate, a, k = zero.copy(), off.copy(), off.copy(), off.copy()
    q[9] = .5
    gate[10] = True
    a[11] = True
    k[12] = True
    prior, now = zero.copy(), zero.copy()
    now[[0, 1, 3, 5, 6, 8, 11]] = 1
    prior[6] = 1
    now[13] = .99
    low = np.array([10, 0, 10, 11, 11, 12, 12, 0, 20, 0, 0, 20, 0, 9.])
    cross = zero.copy()
    cross[6] = 10
    evidence = (one*900, zero, low, cross, zero, zero, prior, now, adjacent)
    data = (a, off, off, off, q, zero, zero, one, ok, one, gate, k, evidence)
    expected = {1: [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13],
                14: [9, 10, 12], 17: [1, 3, 9, 10, 12],
                18: [2, 3, 6, 9, 10, 12], 19: [3, 9, 10, 12],
                20: [1, 2, 3, 6, 9, 10, 12]}
    for source, indices in expected.items():
        row = [0, 2, 101, 0, 0, source, 500, 20, 0, 0, 800]
        assert canonical(row) == tuple(row)
        active = mask(data, row)
        assert np.flatnonzero(active).tolist() == indices
        assert list(scalar(data, row)) == active.tolist()
        for stop in range(1, n):
            short = (*[s[:stop] for s in data[:-1]], tuple(x[:stop] for x in evidence))
            np.testing.assert_array_equal(mask(short, row), active[:stop])
