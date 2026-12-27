"""Audit low-rank interactions on synthetic data without observation caches."""
import numpy as np
from low_rank import prepare, scores, products, fit
from dual import fit_fold


def rows():
    rng = np.random.default_rng(42)
    return [prepare(dict(year=y, views={k: rng.normal(size=(96, 88)).astype('float32')
                                      for k in ('real_rotate', 'perm_rotate')},
                         y=np.tile([-1, 0, 1, 2], 24))) for y in range(2012, 2015)]


def test_masks():
    a, b, _ = rows()
    for name, n in [('base', 0), ('mask', 3), ('common', 9)]:
        actual = a['views'][name][:, 25:].reshape(-1, 3, 21)
        ref = a['views']['real'][:, 25:].reshape(-1, 3, 21)
        np.testing.assert_array_equal(actual[:, :, :n], ref[:, :, :n])
        assert not actual[:, :, n:].any()
        if n <= 3:
            p, q = products(a['views'][name], b['views'][name])
            assert not p.any() and not q.any()


def test_training_only():
    a, b, _ = rows()
    x, z = (r['views']['real'] for r in (a, b))
    p, q = products(x, z)
    np.testing.assert_allclose(p.mean(0), 0., atol=1e-12)
    np.testing.assert_allclose(np.mean(p**2), 1.)
    z[31:] *= -100
    z[:, 25:].reshape(-1, 3, 21)[:, :, :3] = 100
    pp, qq = products(x, z)
    np.testing.assert_array_equal(p, pp)
    np.testing.assert_array_equal(q[:31], qq[:31])


def test_rank_and_projection():
    x = np.arange(60.).reshape(10, 6)
    p, q = scores(x, x[:1])
    assert not p[:, 1:].any() and not q[:, 1:].any()
    np.testing.assert_allclose(p @ p.T, (x-x.mean(0)) @ (x-x.mean(0)).T)
    a, b, _ = rows()
    x, z = (r['views']['real'].astype(float) for r in (a, b))
    p, q = products(x, z)
    rng = np.random.default_rng(9)
    rot, _ = np.linalg.qr(rng.normal(size=(25, 25)))
    x[:, :25] = x[:, :25] @ rot
    z[:, :25] = z[:, :25] @ rot
    u, v = products(x, z)
    np.testing.assert_allclose(p @ q.T, u @ v.T, atol=1e-9)


def test_same_linear_and_label_isolation(tmp_path):
    a, b, c = rows()
    for key in ('real', 'mask', 'base'):
        _, expected = next(fit_fold([a], b, c, key))
        if key == 'base':
            np.savez(tmp_path/'fold_2014_base.npz', linear=expected)
        pair = fit([a], b, c, key, tmp_path)
        np.testing.assert_array_equal(expected, pair['plain'])
        assert np.array_equal(pair['plain'], pair['cross']) == (key != 'real')
        b['y'][:] = c['y'][:] = -1
        check = fit([a], b, c, key, tmp_path)
        np.testing.assert_array_equal(pair['cross'], check['cross'])


def test_low_rank_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables'
    p = pd.read_csv(root/'low_rank'/'paired.csv')
    old = pd.read_csv(root/'paired.csv')
    for key in ('base', 'mask'):
        plain = p[p.model == 'plain_'+key].reset_index(drop=True)
        cross = p[p.model == 'cross_'+key].assign(model='plain_'+key).reset_index(drop=True)
        pd.testing.assert_frame_equal(plain, cross)
    ref = old[old.model == 'linear_base'].assign(model='plain_base').reset_index(drop=True)
    pd.testing.assert_frame_equal(ref, p[p.model == 'plain_base'].reset_index(drop=True))
    g = pd.read_csv(root/'low_rank'/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('cross', 'plain'), ('perm', 'common'), target='real')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.cross_real-w.plain_real)-(w['cross_'+row.reference]-w['plain_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
