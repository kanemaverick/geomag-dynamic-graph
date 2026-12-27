"""Deterministic tests for fixed-inventory spatial negative controls."""
import unittest
import numpy as np

if __package__:
    from . import placebo as p
else:
    import placebo as p


class PlaceboTests(unittest.TestCase):
    def test_seed_order(self):
        starts = {
            42: [21, 66, 4, 50, 60, 59, 18, 17],
            137: [18, 49, 36, 2, 46, 51, 25, 58],
            2026: [45, 29, 3, 10, 43, 56, 18, 30],
        }
        for seed in p.SEEDS:
            expected = np.random.Generator(np.random.PCG64(seed)).permutation(68)
            a = p.order(seed)
            np.testing.assert_array_equal(a[:8], starts[seed])
            np.testing.assert_array_equal(a, expected)
            a[:] = 0
            np.testing.assert_array_equal(p.order(seed), expected)
        for seed in (None, False, 7, 42., "42"):
            with self.assertRaises(ValueError):
                p.order(seed)

    def test_all_submasks_and_donor_direction(self):
        # Exhaust the 1,024 possible masks on ten nonconsecutive slots.
        ix = np.array([0, 2, 8, 11, 18, 24, 37, 46, 62, 67])
        g = np.full(68, -1)
        g[ix] = np.arange(10) % 4
        v = np.ones((1024, 68), bool)
        v[:, ix] = (np.arange(1024)[:, None] & (1 << np.arange(10))) != 0
        d = np.arange(v.size, dtype=float).reshape(v.shape)
        original = d.copy()
        for seed in p.SEEDS:
            actual, donors = p.permute(d, v, g, seed, return_indices=True)
            expected = d.copy()
            identity = np.full_like(donors, -1)
            order = p.order(seed).tolist()
            for row, valid in enumerate(v):
                target = [j for j in ix if valid[j]]
                source = [j for j in order if j in target]
                expected[row, target] = d[row, source]
                identity[row, target] = source
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(donors, identity)
            np.testing.assert_array_equal(d, original)

    def test_missing_ties_and_per_region_counts(self):
        rng = np.random.default_rng(855)
        d = rng.integers(-2, 3, (49, 68)).astype(float)
        g = np.r_[np.repeat(np.arange(4), [10, 7, 10, 5]), np.full(36, -1)]
        v = rng.random(d.shape) > .27
        d[0] = np.nan
        v[1] = False
        d[2] = -3.
        v[2] = True
        d[3, ::3] = np.inf
        d[4, 4:18] = np.nan
        d[5, 1:8] = -0.
        v[6, :32] = False
        v[6, 9] = True
        mask = v & np.isfinite(d) & (g >= 0)
        for seed in p.SEEDS:
            out, donors = p.permute(d, v, g, seed, return_indices=True)
            np.testing.assert_array_equal(mask, donors >= 0)
            np.testing.assert_array_equal(out[~mask], d[~mask])
            np.testing.assert_array_equal(out[2], d[2])
            self.assertEqual(donors[6, 9], 9)
            for i, good in enumerate(mask):
                values = out[i, good]
                np.testing.assert_array_equal(np.sort(values), np.sort(d[i, good]))
                if len(values):
                    self.assertEqual(np.median(values), np.median(d[i, good]))
                now = v[i] & np.isfinite(out[i]) & (g >= 0)
                np.testing.assert_array_equal(np.bincount(g[good], minlength=4),
                                              np.bincount(g[now], minlength=4))

    def test_chunks_future_and_calendar_reset(self):
        rng = np.random.default_rng(194)
        v = rng.random((1051, 68)) > .1
        g = np.arange(68) % 4
        g[32:] = -1
        d = rng.standard_normal(v.shape)
        for seed in p.SEEDS:
            whole = p.permute(d, v, g, seed)
            for cut in (1, 511, 512, 513, 1050):
                changed = d.copy()
                changed[cut:] = np.nan
                np.testing.assert_array_equal(p.permute(changed, v, g, seed)[:cut], whole[:cut])
                np.testing.assert_array_equal(p.permute(d[cut:], v[cut:], g, seed), whole[cut:])

    def test_reject_invalid_contract(self):
        d = np.zeros((2, 68))
        v = np.ones_like(d, bool)
        g = np.zeros(68, int)
        for args in ((d, ~v, g + 4), (d, v, g - 2), (d, v[:, :-1], g), (d, v * 3, g),
                     (d[:, :-1], v[:, :-1], g), (d, v, g[:-1])):
            with self.assertRaises(ValueError):
                p.permute(*args, 42)
        np.testing.assert_array_equal(p.permute(d, v, g - 1, 42), d)
        self.assertEqual(p.permute(d[:0], v[:0], g, 42).shape, (0, 68))


if __name__ == "__main__":
    unittest.main()
