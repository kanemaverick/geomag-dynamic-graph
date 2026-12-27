"""Generated fixtures for heavy-negative weighting."""
import unittest
import numpy as np

if __package__:
    from . import negatives as model
else:
    import negatives as model


def masks(a, q=None, lead=None, z=None):
    n = len(a)
    return model.year_masks(a, np.zeros(n) if q is None else q,
                            np.full(n, 99) if lead is None else lead,
                            np.zeros((n, 4)) if z is None else z)


class NegativeTests(unittest.TestCase):
    def test_ceiling_ties_positive_only_and_maximum(self):
        for n in (1, 49, 50, 51, 100, 101):
            a = np.arange(n, dtype=float)/n + .5/n
            r = masks(a)
            self.assertEqual(int(r["K"].sum()), (n+49)//50)
        a = np.zeros(51)
        b = a.copy()
        a[25] = .8
        b[50], b[4] = .9, .8
        np.testing.assert_array_equal(np.flatnonzero(masks(a, b)["K"]), [4, 25, 50])
        self.assertEqual(masks(np.zeros(51), a)["K"].sum(), 1)
        self.assertFalse(masks(np.zeros(51))["K"].any())
        self.assertEqual(masks([])["K"].size, 0)

    def test_late_zero_early_marginal_distant(self):
        v = np.nextafter(-40., 0.)
        lead = np.array([-1, 0, 1, 2, 3, 4, 99, 99, 99])
        z = np.zeros((len(lead), 4))
        for i in range(4):
            z[i, i] = -50.
        z[4, 0], z[5, 1], z[6, 2], z[7, 3] = -40., -41., v, -40.
        out = masks(np.ones(len(lead)), lead=lead, z=z)
        self.assertFalse(out["V"].any())
        self.assertTrue(out["K"].all())
        np.testing.assert_array_equal(np.flatnonzero(out["N"]), [0, 4, 5, 6, 7, 8])
        np.testing.assert_array_equal(np.flatnonzero(out["D"]), [6, 8])

    def test_ranking_only_uses_included_hours_and_each_year(self):
        a = np.r_[.4, .4, np.zeros(48)]
        b = np.r_[.99, np.zeros(50)]
        chosen = np.r_[masks(a)["N"], masks(b)["N"]]
        self.assertEqual(chosen.sum(), 3)
        w = model.weights(chosen)
        np.testing.assert_allclose(w.sum(), len(chosen))
        self.assertEqual(w[0], w[len(a)])
        self.assertEqual(w[0], 4.*w[-1])
        self.assertNotEqual(w[:len(a)].sum(), len(a))
        self.assertFalse(np.array_equal(w, np.r_[model.weights(chosen[:50]), model.weights(chosen[50:])]))
        # If pooled first, the small-risk year loses its local cut.
        c = np.r_[.8, .7, .6, np.zeros(97)]
        self.assertFalse(masks(np.r_[a, c])["K"][:50].any())
        self.assertTrue(masks(a)["K"].any())

    def test_slow_reference(self):
        rng = np.random.default_rng(20261227)
        for n in (47, 105, 407, 4203):
            a, q = rng.integers(0, 70, (2, n))/100
            lead = rng.choice([-1, 0, 1, 2, 3, 4, 99], n)
            z = rng.integers(-49, 10, (n, 4)).astype(float)
            for i, t in enumerate(lead):
                if -1 <= t <= 2:
                    z[i, t+1] = -50.
            result = masks(a, q, lead, z)
            level = sorted(map(max, a, q), reverse=True)[(n-1)//50]
            ref = []
            for v, u, t, f in zip(a, q, lead, z):
                high = max(v, u) >= level and max(v, u) > 0
                miss = high and t not in [0, 1, 2]
                ref.append([False, high, miss, miss and min(f) > -40])
            np.testing.assert_array_equal(np.column_stack(list(result.values())), ref)

    def test_bad_inputs(self):
        for v in ([np.nan], [np.inf], [-.1], [1.01]):
            with self.assertRaises(ValueError):
                masks(v)
        with self.assertRaises(ValueError):
            masks([.1], lead=[5])
        with self.assertRaises(ValueError):
            masks([0.], z=[[0., 0., 0., np.nan]])
        for m in ([], [0,1], [[True,False]]):
            with self.assertRaises(ValueError):
                model.weights(m)

    def test_noop_weights(self):
        for v in (True, False):
            np.testing.assert_array_equal(model.weights(np.full(20, v)), np.ones(20))


if __name__ == "__main__":
    unittest.main()
