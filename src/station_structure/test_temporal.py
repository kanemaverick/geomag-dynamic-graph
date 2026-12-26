import numpy as np
import torch
from dual import Dual
from temporal import Temporal, pool, reorder, matrices


def test_capacity_and_seed():
    torch.manual_seed(29)
    old = Dual()
    state = torch.get_rng_state()
    torch.manual_seed(29)
    model = Temporal()
    assert torch.equal(torch.get_rng_state(), state)
    for name in ('driver', 'reliability', 'output', 'skip'):
        for a,b in zip(getattr(model, name).parameters(), getattr(old, name).parameters()):
            assert torch.equal(a,b)
    assert sum(p.numel() for layer in (model.station, model.pool)
               for p in layer.parameters()) == 450
    x = torch.randn(4,160)
    assert model(x).shape == (4,)
    for layer, width in zip(model.station, (1, 2, 6)):
        assert layer.in_features == width*21


def test_coarse_invariance():
    x = np.random.default_rng(42).normal(size=(80,6,21))
    y = reorder(x, 2016)
    np.testing.assert_array_equal(x[:,0], y[:,0])
    np.testing.assert_allclose(pool(x), pool(y), atol=1e-12)
    np.testing.assert_array_equal(y[:26], reorder(x[:26], 2016))
    assert not np.array_equal(x, y)


def test_scaling_uses_train_only():
    rng = np.random.default_rng(12)
    def row(year):
        return dict(year=year, y=np.zeros(32), driver=rng.normal(size=(32,25)),
                    cover=rng.normal(size=(32,9)), space=rng.normal(size=(32,6,21)))
    train, val, test = map(row, (2012,2013,2014))
    original = list(matrices([train],val,test,'space'))
    test['space'] += 500.
    val['driver'] -= 500.
    other = list(matrices([train],val,test,'space'))
    for i in range(2):
        np.testing.assert_array_equal(original[i][1],other[i][1])
    np.testing.assert_array_equal(original[0][1][:,:55],original[1][1][:,:55])


def test_space_time_contrasts():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    folder = Path(__file__).parent / 'tables' / 'temporal'
    p = pd.read_csv(folder/'paired.csv')
    g = pd.read_csv(folder/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    pd.testing.assert_frame_equal(g, interactions(p, draws, ('time', 'mean'), ('shuffle',)))
    for r in g.itertuples():
        w = p[p.rule == r.rule].pivot(index='year', columns='model', values=r.metric)
        d = (w.time_space-w.time_shuffle)-(w.mean_space-w.mean_shuffle)
        assert r.total == d.sum()
        assert (r.min_leave, r.max_leave) == ((d.sum()-d).min(), (d.sum()-d).max())
        np.testing.assert_array_equal(w.time_base, w.mean_base)
        np.testing.assert_array_equal(w.mean_order, w.mean_space)


def test_zero_station_input():
    torch.manual_seed(17)
    m = Temporal()
    x = torch.zeros(8,160)
    x[:, :25] = torch.randn(8,25)
    expected = m(x).detach()
    with torch.no_grad():
        for layer in m.station:
            layer.weight.fill_(1)
        m.pool.weight.fill_(1)
        m.reliability.bias.fill_(42)
    assert torch.equal(m(x), expected)
