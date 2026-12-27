"""Only deterministic synthetic hours. Supports package discovery and direct use."""
import unittest
import numpy as np
if __package__:
    from . import driver as d
else:
    import driver as d


def example(t, coupling, dst, a, q):
    v = np.zeros((len(t), 29))
    v[:, 15] = (coupling[t-1] + coupling[t-2] + coupling[t-3]) / 3.
    x, y = np.log1p(100.*a), np.log1p(100.*q)
    base = np.column_stack((x, y, np.minimum(x, y), np.r_[0., np.diff(x)], np.r_[0., np.diff(y)]))
    ctx = d.context(t, v, dst[t-2])
    return {k:d.design(base, ctx, k) for k in d.ARMS}


class Driver(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(61, 69)
        self.w = np.zeros((8, 29))
        self.w[:, 15] = np.arange(-4., 4.)
        self.dst = np.array([-90., -50., -45., -25., -12.5, 0., 1., 70.])

    def test_exact_field(self):
        names = [str(i) for i in range(29)]
        names[14:16] = ["coupling", "vbs_sum3"]
        slots = [*range(25), *range(35, 39)]
        self.assertEqual(d.validate_wind(names, slots), 15)
        for bad, order in [(names[::-1], slots), (names, range(29)),
                           (["vbs_sum3"] + names[1:], slots)]:
            with self.assertRaises(ValueError):
                d.validate_wind(bad, order)

    def test_visible_scale_and_distance(self):
        c = d.context(self.t, self.w, self.dst)
        np.testing.assert_array_equal(c[:, 0], np.tanh(np.arange(-4., 4.)/2.))
        np.testing.assert_allclose(c[:, 1], [-1., -1., -.8, 0., .5, 1., 1., 1.])
        self.w[:, 14] += 100.
        np.testing.assert_array_equal(c, d.context(self.t, self.w, self.dst))

    def test_equal_size_distinct_contrasts(self):
        b = np.array([[3., 1., 1., 0., 0.], [1., 3., 1., -2., 2.], [2., 2., 2., 1., -1.]])
        ctx = np.tile([.5, -1.], (3, 1))
        x = {k:d.design(b, ctx, k) for k in d.ARMS}
        self.assertEqual([u.shape[1] for u in x.values()], [5, 7, 9, 9])
        for k, u in x.items():
            np.testing.assert_array_equal(u[:, :5], b)
            self.assertEqual(u.dtype, np.float64)
            self.assertTrue(u.flags.c_contiguous)
            self.assertEqual(len(d.COLUMNS[k]), u.shape[1])
        np.testing.assert_array_equal(x["D1"][:, :7], x["D0"])
        np.testing.assert_array_equal(x["D2"][:, :7], x["D0"])
        np.testing.assert_array_equal(x["D1"][:, 7:], [[.5, -1.], [-.5, 1.], [0., 0.]])
        np.testing.assert_array_equal(x["D2"][:, 7:], ctx * 2.)

    def test_future_changes_do_not_move_any_prefix_score(self):
        rng = np.random.default_rng(42)
        c, dst = rng.normal(size=72), rng.uniform(-45., 0., 72)
        a, q = rng.uniform(size=(2, 8))
        x = example(self.t, c, dst, a, q)
        for i, t in enumerate(self.t):
            u, v, p, r = (z.copy() for z in (c, dst, a, q))
            u[t:] = 3.
            v[t-1:] = -100.
            p[i+1:], r[i+1:] = 0., 1.
            z = example(self.t, u, v, p, r)
            for k, old in x.items():
                coef = np.linspace(-1., 1., old.shape[1])
                np.testing.assert_array_equal(old[:i+1], z[k][:i+1])
                np.testing.assert_array_equal((old @ coef)[:i+1], (z[k] @ coef)[:i+1])

    def test_invalid_inputs(self):
        for t in (self.t+1, self.t[::-1], self.t.astype(float)):
            with self.assertRaises(ValueError):
                d.context(t, self.w, self.dst)
        for bad in (np.nan, np.inf, 8.01):
            self.w[0, 15] = bad
            with self.assertRaises(ValueError):
                d.context(self.t, self.w, self.dst)
        b = np.ones((8, 5))
        for c, arm in [(np.ones((7, 2)), "F"), (np.ones((8, 2)), "bad"),
                       (np.full((8, 2), np.nan), "D1")]:
            with self.assertRaises(ValueError):
                d.design(b, c, arm)


if __name__ == "__main__":
    unittest.main()
