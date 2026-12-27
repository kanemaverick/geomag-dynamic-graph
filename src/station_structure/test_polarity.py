"""Frozen main effects, direction and fold reuse."""
import numpy as np
from coupling import compose, driver
from polarity import REUSE, separate
from excursion import train_blocks


def example():
    k = np.arange(1, 8)
    d = driver(np.array([6., 3., -4., -8., -3., 1., np.nan, -5.]), k)
    obs = np.zeros((len(k), 3, 6))
    obs[:, :, -1] = [.5, 0., .1]
    result = {}
    for family, a in [('real', obs), ('perm', obs[:, ::-1])]:
        v = compose(np.zeros((len(k), 25)), d, a)
        result.update({family+'_'+key: value for key, value in v.items()})
    return result


def test_main_stays_real():
    old = example()
    new = separate(dict(views=old))['views']
    assert len(new) == 10
    for x in new.values():
        np.testing.assert_array_equal(x[:, :47], old['real_main'][:, :47])
    assert np.any(old['perm_coupled'][:, :47] != new['perm_signed'][:, :47])
    np.testing.assert_array_equal(new['perm_signed'][:, 47:], old['perm_coupled'][:, 47:])
    np.testing.assert_array_equal(new['real_main'], new['perm_main'])


def test_directions():
    new = separate(dict(views=example()))['views']
    for family in ('real', 'perm'):
        u, d, s, a = (new[family+'_'+view][:, 47:]
                      for view in ('up', 'down', 'signed', 'absolute'))
        np.testing.assert_array_equal(u-d, s)
        np.testing.assert_array_equal(u+d, a)
        np.testing.assert_array_equal(np.flatnonzero(u.any(axis=1)), [1, 2])
        np.testing.assert_array_equal(np.flatnonzero(d.any(axis=1)), [3, 4])
        assert (u*d == 0).all()
    np.testing.assert_allclose(new['real_up'][1, 47:], np.tanh(.8)*np.array([.5, 0., .1]))


def test_copy_mapping(tmp_path, monkeypatch):
    # Different sentinel predictions in every source slot catch wrong-family reuse.
    for name, a in [('main', .1), ('coupled', .3)]:
        np.savez(tmp_path/f'fold_2015_{name}.npz', real=[a, a], perm=[.8, .8])
    monkeypatch.setattr('excursion.fold_arrays', lambda *args: ())
    monkeypatch.setattr('excursion.logistic', lambda: np.array([.7, .7]))
    monkeypatch.setattr('excursion.choose', lambda *args: (.5, dict(false=0, raw=0)))
    monkeypatch.setattr('excursion.metrics', lambda *args: {})
    rows = [dict(year=y, y=[0], issue=[1]) for y in (2014, 2015)]
    out = tmp_path/'result'
    train_blocks(rows, out, 2015, ('main', 'signed'), previous=tmp_path, reuse=REUSE)
    for name, expected in [('main', [.1, .1]), ('signed', [.3, .7])]:
        with np.load(out/f'fold_2015_{name}.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal([z['real'][0], z['perm'][0]], expected)


def test_polarity_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'polarity'
    p = pd.read_csv(root/'paired.csv')
    pd.testing.assert_frame_equal(p[p.model == 'real_main'].reset_index(drop=True),
                                  p[p.model == 'perm_main'].assign(model='real_main').reset_index(drop=True))
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('real', 'perm'), ('main', 'signed', 'down', 'absolute'), target='up')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.real_up-w['real_'+row.reference])-(w.perm_up-w['perm_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
