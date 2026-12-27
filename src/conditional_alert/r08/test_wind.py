"""Synthetic tests for a fixed solar-wind interaction."""
import unittest
import numpy as np

if __package__:
    from .wind import ARMS, field_slot, factor, matrix
else:
    from wind import ARMS, field_slot, factor, matrix


class TestWind(unittest.TestCase):
    def test_driver_identity(self):
        names = ["w" + str(k) for k in range(29)]
        names[15] = "vbs_sum3"
        slots = [*range(25), *range(35, 39)]
        self.assertEqual(field_slot(names, slots), 15)
        with self.assertRaises(ValueError):
            field_slot(names[1:] + names[:1], slots)
        with self.assertRaises(ValueError):
            field_slot(names, slots[::-1])
        names[21] = "vbs_sum3"
        with self.assertRaises(ValueError):
            field_slot(names, slots)

    def test_signed_factor_and_no_rescaling(self):
        x = np.zeros((5, 64))
        x[:, 15] = [-8., -2., 0., 2., 8.]
        x[:, 14] = 100.
        before = x.copy()
        np.testing.assert_array_equal(factor(x), np.tanh([-4., -1., 0., 1., 4.]))
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(factor(x[2:4]), factor(x)[2:4])

    def test_all_five_designs(self):
        i = np.array([False, True, True, True])
        p = np.array([np.nan, 3., 0., 2.])
        q = np.array([np.nan, 1., .5, 0.])
        g = np.array([.6, -.5, .25, 0.])
        expected = {
            "Mg": [[1, 0, -.5, 0], [1, 0, .25, 0], [1, 0, 0, 0]],
            "Pa": [[1, 3, -.5, 0], [1, 0, .25, 0], [1, 2, 0, 0]],
            "Pg": [[1, 3, -.5, -1.5], [1, 0, .25, 0], [1, 2, 0, 0]],
            "Qa": [[1, 1, -.5, 0], [1, .5, .25, 0], [1, 0, 0, 0]],
            "Qg": [[1, 1, -.5, -.5], [1, .5, .25, .125], [1, 0, 0, 0]],
        }
        self.assertEqual(tuple(expected), ARMS)
        for arm in ARMS:
            x = matrix(i, p, q, g, arm)
            self.assertTrue(x.flags.c_contiguous)
            self.assertEqual(x.dtype, np.float64)
            np.testing.assert_array_equal(x, [[0.] * 4] + expected[arm])
            self.assertEqual(x[0] @ np.arange(4.), 0.)

    def test_empty_and_disabled(self):
        for arm in ARMS:
            self.assertEqual(matrix([], [], [], [], arm).shape, (0, 4))
            x = matrix([0, 0], [5., 6.], [1., 2.], [1., -1.], arm)
            np.testing.assert_array_equal(x, np.zeros((2, 4)))
        for v in ("P", "Q"):
            a = ([True], [8.], [8.], [0.])
            np.testing.assert_array_equal(matrix(*a, v + "a"), matrix(*a, v + "g"))

    def test_no_future_or_ineligible_influence(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(-5., 5., (100, 64))
        p, q = rng.uniform(0., 8., (2, 100))
        i = np.arange(100) % 4 != 0
        y = x.copy()
        y[51:] *= -1.
        for arm in ARMS:
            a = matrix(i, p, q, factor(x), arm)
            b = matrix(i, p, q, factor(y), arm)
            np.testing.assert_array_equal(a[:51], b[:51])
            np.testing.assert_array_equal(a[~i], 0.)

    def test_reject_invalid_values(self):
        for z in (np.nan, np.inf, -8.001):
            x = np.zeros((1, 64))
            x[0, 15] = z
            with self.assertRaises(ValueError):
                factor(x)
        with self.assertRaises(ValueError):
            factor(np.zeros((1, 29)))
        for data in (([2], [1], [1], [0], "Qa"), ([1], [1], [-1], [0], "Qg"),
                     ([1], [9], [1], [0], "Pa"), ([1], [1], [1], [2], "Mg"),
                     ([1], [1], [1], [], "Mg"), ([1], [1], [1], [0], "Q")):
            with self.assertRaises(ValueError):
                matrix(*data)


if __name__ == "__main__":
    unittest.main()
