"""Audit seed isolation and fold selection without reading private caches."""
import numpy as np
import pandas as pd
import torch

from common_field import NEW_SEEDS, REPEAT, repeat_fold
from dual import SEEDS
from pulse import fit
from review import common_interactions


def example(year):
    rng = np.random.default_rng(year)
    return dict(year=year, y=np.tile([-1, 0, 1, 2], 8),
                views={v: rng.normal(size=(32, 88)).astype('float32') for v in REPEAT})


def test_seed_routing(monkeypatch, tmp_path):
    import pulse
    assert SEEDS == (17, 29, 43)
    assert NEW_SEEDS == (59, 71, 89)
    assert not set(SEEDS) & set(NEW_SEEDS)
    calls = []

    def spy(x, y, w, z, seed):
        assert len(y) == len(w) == len(x) == 32 and len(z) == 64
        calls.append(seed)
        return np.full(len(z), seed/100.)

    monkeypatch.setattr(pulse, 'fit_gate', spy)
    data, val, test = [example(y) for y in range(2012, 2015)]
    for i, key in enumerate(('rotate', 'vector', 'full')):
        np.savez(tmp_path/f'fold_2014_{key}.npz', real=np.full(64, i), perm=np.full(64, i+3))
    for view, expected in zip(REPEAT, (0, 1, 3, 4, 2), strict=True):
        calls.clear()
        pred = repeat_fold(tmp_path, [data], val, test, view)
        np.testing.assert_array_equal(pred['old'], expected)
        np.testing.assert_allclose(pred['new'], np.mean(NEW_SEEDS)/100)
        assert tuple(calls) == NEW_SEEDS
    calls.clear()
    fit([data], val, test, 'real_rotate')
    assert tuple(calls) == SEEDS


def test_reproducibility():
    torch.set_num_threads(1)
    data, val, test = [example(y) for y in range(2012, 2015)]
    args = ([data], val, test, 'real_rotate')
    a = fit(*args, seeds=NEW_SEEDS)
    b = fit(*args)
    assert not np.array_equal(a, b)
    test['y'][:] = -1
    val['y'][:] = -1
    np.testing.assert_array_equal(a, fit(*args, seeds=NEW_SEEDS))


def test_seed_contrast():
    rows = []
    for family, scale in [('old', 1), ('new', 3)]:
        for rule in ('cool3', 'merge24'):
            for view, count in zip(REPEAT, [8, 4, 3, 1, 0], strict=True):
                rows.append(dict(rule=rule, year=2015, model=family+'_'+view, early=scale*count,
                                 hits=scale*count+1, false=count))
    result = common_interactions(pd.DataFrame(rows), np.zeros((10, 1), int),
                                 REPEAT[:4], ('old', 'new'))
    assert len(result) == 12
    for row in result.itertuples():
        expected = 2 if row.family == 'old' or row.metric == 'false' else 6
        assert row.total == row.low == row.high == expected
        assert row.min_leave == row.max_leave == 0


def test_seed_archive():
    from pathlib import Path
    root = Path(__file__).parent / 'tables'
    p = pd.read_csv(root/'seed'/'paired.csv')
    old = pd.read_csv(root/'basis'/'paired.csv')
    for key in REPEAT:
        orig = old[old.model == key].reset_index(drop=True)
        copy = p[p.model == 'old_'+key].assign(model=key).reset_index(drop=True)
        pd.testing.assert_frame_equal(orig, copy)
    g = pd.read_csv(root/'seed'/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    pd.testing.assert_frame_equal(g, common_interactions(p, draws, REPEAT[:4], ('old', 'new')))
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        k = row.family+'_'
        delta = (w[k+'real_rotate']-w[k+'real_vector'])-(w[k+'perm_rotate']-w[k+'perm_vector'])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
