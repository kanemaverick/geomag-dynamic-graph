"""Deterministic checks on synthetic streams only."""
import unittest
import numpy as np

if __package__:
    from . import ablation as ab
else:
    import ablation as ab


class AblationTests(unittest.TestCase):
    def setUp(self):
        self.data = np.array([[.15, .40, .80, .30, .03],
                              [.11, .13, .17, .03, .02],
                              [.05, .01, .04, .20, .06],
                              [.22, .95, .19, .23, .35]], dtype=np.float64)

    def test_exact_input_pairs(self):
        expected = {"F": (0, 2), "F_AV": (0, 3), "F_UQ": (1, 2), "F_UV": (1, 3)}
        original = self.data.copy()
        for arm, (l, r) in expected.items():
            ref = np.log1p(100. * self.data[[l, r]].T)
            out = ab.design(arm, *self.data)
            self.assertEqual(out.shape, (5, 5))
            self.assertEqual(out.dtype, np.float64)
            self.assertTrue(out.flags.c_contiguous)
            np.testing.assert_array_equal(out[:, :2], ref)
            np.testing.assert_array_equal(out[:, 2], ref.min(axis=1))
            np.testing.assert_array_equal(out[0, 3:], np.zeros(2))
            np.testing.assert_array_equal(out[1:, 3:], ref[1:] - ref[:-1])
        np.testing.assert_array_equal(self.data, original)
        self.assertEqual(len(set(ab.PAIRS)), 5)

    def test_controls_and_coincident_streams(self):
        a, am, q, qm = self.data
        ref = ab.design("F", a, am, q, qm)
        for arm in ab.INPUTS:
            np.testing.assert_array_equal(ab.design(arm, a, a, q, q), ref)
        for arm, selected in ab.INPUTS.items():
            x = ab.design(arm, *self.data)
            for k, name in enumerate(("A", "AM", "Q", "QM")):
                new = self.data.copy()
                new[k] = 0.
                self.assertEqual(np.array_equal(x, ab.design(arm, *new)), name not in selected)

    def test_hour_before_filter_and_year_reset(self):
        for arm in ab.INPUTS:
            x = ab.design(arm, *self.data)
            keep = np.array([True, False, True, True, False])
            # An ineligible previous hour still determines the next difference.
            np.testing.assert_array_equal(x[keep][1, 3:], x[2, :2] - x[1, :2])
            self.assertFalse(np.array_equal(x[keep][1, 3:], x[2, :2] - x[0, :2]))
            next_year = ab.design(arm, *self.data[:, 2:])
            np.testing.assert_array_equal(next_year[0, 3:], np.zeros(2))
            np.testing.assert_array_equal(next_year[1:], x[3:])

    def test_future_changes(self):
        for arm in ab.INPUTS:
            x = ab.design(arm, *self.data)
            for n in range(1, self.data.shape[1]):
                future = self.data.copy()
                future[:, n:] = 1. - future[:, n:]
                np.testing.assert_array_equal(ab.design(arm, *future)[:n], x[:n])
                np.testing.assert_array_equal(ab.design(arm, *self.data[:, :n]), x[:n])

    def test_invalid_finite_and_extremes(self):
        for bad in (-1.e-12, 1. + 1.e-12, np.nan, np.inf):
            values = self.data.copy()
            values[3, 0] = bad
            with self.assertRaises(ValueError):
                ab.design("F", *values)
        with self.assertRaises(ValueError):
            ab.design("missing", *self.data)
        with self.assertRaises(ValueError):
            ab.design("F", *self.data[:3], self.data[3, :-1])
        for bad in (np.empty(0), np.ones((3, 1))):
            with self.assertRaises(ValueError):
                ab.design("F", *([bad] * 4))
        np.testing.assert_array_equal(ab.design("F", *([[0.]] * 4)), np.zeros((1, 5)))
        self.assertEqual(ab.design("F", *([[1.]] * 4))[0, 2], np.log1p(100.))


if __name__ == "__main__":
    unittest.main()
