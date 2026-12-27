"""Synthetic checks of arrival time, controls, masks, fitting and common support."""
import unittest

import numpy as np

from ..features import station_features
from . import r06_core as m


class Arrivals(unittest.TestCase):
    def setUp(self):
        self.lat = np.array([4., -39., 40., 59., -60., 88., 33.])
        self.sel = np.array([True] * 6 + [False])
        self.d = np.random.default_rng(59).normal(size=(371, 7))
        self.d[0] = np.nan
        self.t = np.arange(61, 369)

    def inputs(self, d, arms=m.VIEWS):
        return m.latest(2012, self.t, d, self.lat, self.sel, arms)

    def lag(self, d):
        params = dict(selected=self.sel, fill=np.zeros(49), center=np.zeros(49),
                      std=np.ones(49), locked=np.zeros(49, dtype=bool))
        return m.old(2012, self.t, np.ones((len(self.t), 29)), d, self.lat, self.sel,
                     params, station_features)

    def test_only_new_observation(self):
        t = 201
        i = t - 61
        d = self.d.copy()
        d[t-1, :2] = [8., 20.]
        np.testing.assert_array_equal(self.lag(d)[:i+1], self.lag(self.d)[:i+1])
        a, b, _ = self.inputs(self.d)
        c, v, _ = self.inputs(d)
        np.testing.assert_array_equal(a[:i+1], c[:i+1])
        np.testing.assert_array_equal(b['S'][:i], v['S'][:i])
        np.testing.assert_array_equal(v['S'][i, :3], [14., 6., 0.])
        np.testing.assert_array_equal(v['N42'], b['N42'])

    def test_future_and_masks(self):
        d = self.d.copy()
        d[201:, :] = np.nan
        a, b, _ = self.inputs(self.d)
        c, v, _ = self.inputs(d)
        stop = 201 - 61 + 1
        np.testing.assert_array_equal(a[:stop], c[:stop])
        for k in v:
            np.testing.assert_array_equal(b[k][:stop], v[k][:stop])
        np.testing.assert_array_equal(self.lag(d)[:stop], self.lag(self.d)[:stop])

    def test_background_oracle(self):
        self.d[100:129, 2:5] = np.nan
        _, v, stats = self.inputs(self.d)
        for t in (61, 86, 109, 135, 170, 212, 368):
            row, h = t - 61, t - 1
            for b in range(3):
                pools = {k: [] for k in ('S', 'D', 'Pnear', 'Pfar')}
                corrections = 0
                for j in (2*b, 2*b+1):
                    x = self.d[h, j]
                    if not np.isfinite(x):
                        continue
                    bank = {}
                    for arm, start in [('D', 24), ('Pnear', 12), ('Pfar', 36)]:
                        bank[arm] = [self.d[k, j] for k in range(h-start, h-start-168, -24)
                                     if k >= 0 and np.isfinite(self.d[k, j])]
                    use = min(map(len, bank.values())) >= 4
                    corrections += use
                    pools['S'].append(x)
                    for arm in bank:
                        pools[arm].append(x-np.median(bank[arm]) if use else x)
                self.assertEqual(stats['correctable'][row, b], corrections)
                for k, s in pools.items():
                    target = [np.nan] * 3 if len(s) < 2 else [
                        np.median(s), np.median(abs(np.array(s)-np.median(s))),
                        sum(q < 0 for q in s) / len(s)]
                    np.testing.assert_allclose(v[k][row, 3*b:3*b+3], target, rtol=0., atol=1e-14)

    def test_no_year_wrap_and_simultaneous_fallback(self):
        d = np.full_like(self.d, -2.)
        d[0] = np.nan
        d[240:] = 9999.
        c, v, s = self.inputs(d)
        np.testing.assert_array_equal(s['band_n'], [2, 2, 2])
        for arm in ('D', 'Pnear', 'Pfar'):
            np.testing.assert_array_equal(v[arm][0], v['S'][0])
            np.testing.assert_array_equal(v[arm][109-61], v['S'][109-61])
            np.testing.assert_array_equal(v[arm][110-61], np.zeros(9))
        np.testing.assert_array_equal(c[0], [1., 0., 1., 0., 1., 0.])

    def test_empty_and_one_station(self):
        self.sel[1:4] = False
        c, v, _ = self.inputs(self.d)
        np.testing.assert_array_equal(c[0], [1., 0., 0., 0., 1., 0.])
        for a in v.values():
            self.assertTrue(np.isnan(a[:, :6]).all())
            self.assertTrue(np.isfinite(a[:, 6:]).all())

    def test_noise_and_prefix(self):
        self.d[104, 0] = np.nan
        c, v, _ = self.inputs(self.d)
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, 2012])))
        noise = g.standard_normal((371, 9))[self.t-1]
        ok = np.isfinite(v['S'])
        np.testing.assert_array_equal(v['N42'], np.where(ok, noise, np.nan))
        x = self.lag(self.d)
        results = {}
        for arm in m.VIEWS:
            a = m.raw_new(c, v, arm)
            results[arm] = m.design(x, a, m.fit_scale(a[:200]), arm)
        np.testing.assert_array_equal(results['L'][:, :49], x)
        np.testing.assert_array_equal(results['W'][:, m.W], 1.)
        np.testing.assert_array_equal(results['W'][:, m.R], 0.)
        for k in v:
            np.testing.assert_array_equal(results[k][:, :55], results['C'][:, :55])

    def test_scale_only_on_training(self):
        a = np.tile(np.arange(20.)[:, None], (1, 15))
        a[:, :2] = np.nan
        a[:10, 2] = 100.
        a[19, 3] = 1.e6
        s = m.fit_scale(a[:10])
        x = m.design(np.zeros((20, 49)), a, s, 'S')
        np.testing.assert_array_equal(x[:, 49:52], 0.)
        self.assertEqual(x[-1, 52], 8.)
        self.assertEqual(s['fill'][3], 4.5)

    def test_absence_from_control_is_not_a_signal(self):
        x = self.d.copy()
        x[:, 6] = 1.e8
        _, v, _ = self.inputs(x)
        _, y, _ = self.inputs(self.d)
        for k in v:
            np.testing.assert_array_equal(v[k], y[k])


class Models(unittest.TestCase):
    def test_contiguous_labels(self):
        t = np.arange(61, 71)
        z = np.arange(10.)
        z[5] = np.nan
        y = m.targets(t, z)
        np.testing.assert_array_equal(y[0], [0., 1., 2., 3.])
        self.assertTrue(np.isnan(y[-3:]).all())
        self.assertTrue(np.isnan(y[2:6]).any(1).all())
        with self.assertRaises(ValueError):
            m.targets(t[[0, 1, 2, 4]], z[:4])

    def test_ridge_reference(self):
        g = np.random.default_rng(7)
        x = g.normal(size=(4101, 64))
        y = g.normal(size=(len(x), 4)) + np.arange(4)
        b = m.fit_ridge(x, y)
        z = np.column_stack((np.ones(len(x)), x))
        reference = np.linalg.solve(z.T @ z + np.diag([0.] + [10.] * 64), z.T @ y)
        np.testing.assert_allclose(b["coef"], reference, atol=1e-12)
        d = np.full(len(x), -36.)
        np.testing.assert_allclose(m.predict_ridge(b, x, d), z @ reference + d[:, None], atol=1e-12)

    def test_past_excluded(self):
        y = np.array([[-90., -50., -45., -35.], [25., -50., -45., -35.]])
        np.testing.assert_array_equal(m.rank(y), [.5, .5])

    def test_binary_classes(self):
        x = np.zeros((24, 64))
        for y in (np.zeros(len(x)), np.ones(len(x))):
            with self.assertRaises(ValueError):
                m.fit_logit(x, y)
        b = m.fit_logit(x, np.arange(24) < 3)
        np.testing.assert_allclose(m.predict_logit(b, x), 3/24, atol=1e-8)

    def test_logistic_reference(self):
        g = np.random.default_rng(428)
        x = g.normal(size=(4181, 64))
        y = (g.random(len(x)) < .035).astype(float)
        b = m.fit_logit(x, y)
        p = m.predict_logit(b, x)
        grad = x.T @ (p-y) + 10*b["coef"][1:]
        self.assertLessEqual(np.max(abs(grad)), 1.01e-7)
        self.assertLessEqual(abs((p-y).sum()), 1.01e-7)

    def test_extreme_scores(self):
        np.testing.assert_array_equal(m.expit(np.array([-1.e4, 0., 1.e4])), [0., .5, 1.])
