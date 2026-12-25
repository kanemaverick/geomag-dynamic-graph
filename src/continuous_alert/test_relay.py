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
