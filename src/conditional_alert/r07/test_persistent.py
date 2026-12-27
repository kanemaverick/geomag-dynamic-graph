"""Synthetic tests for co-observed signs and the fixed-width extension."""
import itertools
import unittest
import numpy as np

if __package__:
    from . import persistent as p
else:
    import persistent as p


class PersistenceTests(unittest.TestCase):
    def test_all_patterns(self):
        # Exhaustive two-hour signs, zeros and missing values on three stations.
        choices = [-2., 0., 1., np.nan]
        pairs = np.array(list(itertools.product(choices, repeat=6))).reshape(-1, 2, 3)
        common, same, shifted, ev = p.persistence(
            np.arange(2, 2 * len(pairs) + 1, 2), pairs.reshape(-1, 3),
            [0., 12., -26.], np.ones(3, bool))
        self.assertTrue((common[:, [4, 8]] == 0).all())
        self.assertTrue(np.isnan(common[:, [5, 6, 7, 9, 10, 11]]).all())
        expected = np.full((len(pairs), 6), np.nan)
        for i, pair in enumerate(pairs):
            members = [(a < 0, b < 0) for a, b in pair.T if np.isfinite(a) and np.isfinite(b)]
            n = len(members)
            expected[i, 0] = n / 3
            self.assertEqual(ev["intersection"][i, 0], n)
            self.assertEqual(ev["shift_neg"][i, 0], sum(b for _, b in members))
            if n < 2:
                continue
            left, right = zip(*members)
            a, b = sum(left) / n, sum(right) / n
            f = sum(u and v for u, v in members) / n
            g = sum(left[j] and right[j - 1] for j in range(n)) / n
            expected[i, 1:] = [a, b, a*b, f-a*b, g-a*b]
        actual = np.column_stack((common[:, :4], same[:, 0], shifted[:, 0]))
        np.testing.assert_array_equal(actual, expected)

    def test_inventory_and_edges(self):
        lat = np.array([0., 39.9, -40., 59.9, -60., 88., 35., 0.])
        take = np.array([1, 1, 1, 1, 1, 1, 0, 1], bool)
        d = np.array([[-1., 1., -2., 0., -4., -3., -99., np.nan],
                      [-1., 0., 2., -3., -4., -8., -99., -1.]])
        a, t, b, e = p.persistence([2], d, lat, take)
        np.testing.assert_array_equal(e["band_n"], [3, 2, 2])
        np.testing.assert_array_equal(e["intersection"], [[2, 2, 2]])
        np.testing.assert_array_equal(a[0, ::4], [2/3, 1., 1.])
        np.testing.assert_array_equal(t, [[.25, -.25, 0.]])
        np.testing.assert_array_equal(b, [[-.25, .25, 0.]])
        np.testing.assert_array_equal(e["curr_neg"], e["shift_neg"])
        # First and last columns are present but never at both times.
        q = np.array([[-1., 0., np.nan], [np.nan, -1., 0.]])
        a, t, b, e = p.persistence([2], q, lat[:3], take[:3])
        self.assertEqual(a[0, 0], .5)
        self.assertTrue(np.isnan(a[0, 1:4]).all() and np.isnan(t).all() and np.isnan(b).all())

    def test_roll_direction_and_no_leakage(self):
        d = np.array([[-1., 0., 0., 0.], [1., np.nan, 0., -3.], [0., 2., -4., 1.]])
        lat = np.zeros(4)
        take = np.ones(4, bool)
        a, t, b, e = p.persistence([2], d, lat, take)
        self.assertEqual(e["cyclic_neg"][0, 0], 1)
        self.assertEqual(e["same_neg"][0, 0], 0)
        self.assertEqual(b[0, 0], 1/3 - 1/9)
        d[2] = np.nan
        for orig, alt in zip((a, t, b), p.persistence([2], d, lat, take)[:3]):
            np.testing.assert_array_equal(orig, alt)
        for ix in ([1], [4], [2, 2], [3, 2], []):
            with self.assertRaises(ValueError):
                p.persistence(ix, d, lat, take)
        zero, same, cyclic, _ = p.persistence([2], d, lat, ~take)
        self.assertTrue((zero[0, ::4] == 0.).all() and np.isnan(same).all() and np.isnan(cyclic).all())

    def test_fixed_width(self):
        base = np.ones((2, 64))
        common = np.arange(24, dtype=float).reshape(2, 12)
        scale = dict(fill=np.zeros(15), center=np.zeros(15), std=np.ones(15),
                     locked=np.arange(15) == 1)
        values = {}
        for arm in ("M", "T", "P"):
            raw = p.raw_persistence(common, np.ones((2, 3)), -np.ones((2, 3)), arm)
            values[arm] = p.extend(base, raw, scale, arm)
            self.assertEqual(values[arm].shape, (2, 79))
            self.assertTrue(values[arm].flags.c_contiguous)
            np.testing.assert_array_equal(values[arm][:, :64], base)
            np.testing.assert_array_equal(values[arm][:, :76], values["M"][:, :76])
            self.assertTrue((values[arm][:, 65] == 0).all() and (values[arm][:, 75] == 8).all())
        self.assertTrue((values["M"][:, 76:] == 0).all())
        self.assertTrue((values["T"][:, 76:] == -values["P"][:, 76:]).all())

    def test_gradient_and_fit(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((239, 79))
        y = (np.arange(len(x)) % 9 == 0).astype(float)
        b = rng.normal(0., .1, 80)
        f, g, h = p._objective(x, y, b)
        u = rng.normal(size=b.shape)
        eps = 1.e-6
        hi = p._objective(x, y, b + eps*u)
        lo = p._objective(x, y, b - eps*u)
        self.assertAlmostEqual((hi[0] - lo[0])/(2*eps), g@u, places=6)
        np.testing.assert_allclose((hi[1] - lo[1])/(2*eps), h@u, atol=1.e-7, rtol=1.e-7)
        model = p.fit_logit(x, y)
        pred = p.score(model, x)
        self.assertLessEqual(abs((pred-y).sum()), 1.e-7)
        self.assertLessEqual(np.max(abs(x.T@(pred-y) + 10*model["coef"][1:])), 1.e-7)
        for single in (np.zeros(len(y)), np.ones(len(y))):
            with self.assertRaises(ValueError):
                p.fit_logit(x, single)


if __name__ == "__main__":
    unittest.main()
