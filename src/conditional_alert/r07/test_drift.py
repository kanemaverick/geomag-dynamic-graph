"""Synthetic tests for causal, within-year median adjustment."""
import unittest
import numpy as np

if __package__:
    from .drift import annual, reference, LIMIT
else:
    from drift import annual, reference, LIMIT


class TestDrift(unittest.TestCase):
    def test_reference_even_and_odd(self):
        self.assertEqual(reference([7., -4., 1., 4.]), 2.5)
        self.assertEqual(reference([7., 1., -4.]), 1.)

    def test_167_168_and_current_excluded(self):
        t = np.arange(170)
        z = np.linspace(-1., 1., t.size)
        z[168] = 100.
        a = annual(t, t >= 0, z, 0.)
        np.testing.assert_array_equal(a["logits"][:168], z[:168])
        self.assertTrue(np.isnan(a["median"][167]))
        self.assertEqual(a["count"][168], 168)
        self.assertEqual(a["median"][168], (z[83] + z[84]) / 2)
        self.assertEqual(a["logits"][168], z[168] - a["median"][168])

    def test_expiry_left_included_gaps_and_fallback(self):
        t = np.r_[np.arange(168), 720, 721, 2000]
        ok = t < 168
        z = np.where(ok, .25, -5.)
        a = annual(t, ok, z, 0.)
        self.assertEqual(a["count"][-3:].tolist(), [168, 167, 0])
        self.assertEqual(a["logits"][-3:].tolist(), [-5.25, -5., -5.])

    def test_clipping_is_strict_and_no_feedback(self):
        t = np.arange(900)
        for level in (-3., -LIMIT, 0., LIMIT, 3.):
            a = annual(t, t >= 0, np.full(t.shape, level), 0.)
            np.testing.assert_array_equal(a["median"][168:], level)
            np.testing.assert_array_equal(a["logits"][168:], level - np.clip(level, -LIMIT, LIMIT))
            np.testing.assert_array_equal(a["lower"][168:], level < -LIMIT)
            np.testing.assert_array_equal(a["upper"][168:], level > LIMIT)
            self.assertEqual(a["count"][-1], 720)

    def test_brute_force_sparse_clock(self):
        rng = np.random.default_rng(42)
        t = np.cumsum(rng.integers(1, 4, size=1200))
        ok = rng.random(t.size) > .3
        z = np.where(ok, rng.normal(size=t.size) + t / 500. - 2., 200.)
        original = z.copy()
        a = annual(t, ok, z, .1)
        for i, hour in enumerate(t):
            w = z[(t >= hour - 720) & (t < hour) & ok]
            self.assertEqual(a["count"][i], w.size)
            d = 0.
            if w.size >= 168:
                self.assertEqual(a["median"][i], np.median(w))
                d = np.clip(np.median(w) - .1, -np.log(2.), np.log(2.))
            self.assertEqual(a["shift"][i], d)
            self.assertEqual(a["logits"][i], z[i] - d)
        np.testing.assert_array_equal(z, original)

    def test_prefix_independence_and_year_reset(self):
        t = np.arange(61, 1100)
        ok = t % 7 != 0
        z = np.sin(t / 100.)
        a = annual(t, ok, z, .1)
        b = annual(t, ok & (t < 850), np.where(t < 850, z, 500.), .1)
        for key in a:
            before = (t < 850) if key == "logits" else (t <= 850)
            np.testing.assert_array_equal(a[key][before], b[key][before])
        c = annual(t[:190], ok[:190], z[:190], .1)
        self.assertEqual(c["count"][0], 0)
        np.testing.assert_array_equal(c["logits"], z[:190])
        d = annual(t, np.zeros_like(ok), z, .1)
        np.testing.assert_array_equal(d["logits"], z)

    def test_invalid_inputs_and_empty_clock(self):
        for x in ([], [np.nan], [np.inf], [[1.]]):
            with self.assertRaises(ValueError):
                reference(x)
        for t, ok, z, m in (([1, 1], [True]*2, [0.]*2, 0.),
                             ([2, 1], [True]*2, [0.]*2, 0.),
                             ([-1], [True], [0.], 0.),
                             ([2.1], [True], [0.], 0.),
                             ([1], [1], [0.], 0.),
                             ([1], [True], [np.nan], 0.),
                             ([1], [True], [0.], np.inf),
                             ([1], [True], [], 0.)):
            with self.assertRaises(ValueError):
                annual(t, ok, z, m)
        self.assertEqual(annual(np.arange(0), np.zeros(0, bool), [], 0.)["count"].size, 0)


if __name__ == "__main__":
    unittest.main()
