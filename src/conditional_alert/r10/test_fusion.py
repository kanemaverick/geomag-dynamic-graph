"""Deterministic tests for a single synthetic hourly network."""
import unittest
import numpy as np
if __package__:
    from .fusion import common_stations, wind_terms, design, columns
else:
    from fusion import common_stations, wind_terms, design, columns


class SyntheticNetwork(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(61, 69)
        self.delta = np.tile(np.array([-12., -8., -3., -90., 100., 500., 2.]), (72, 1))
        self.lat = np.array([39.9, -39.9, 0., -40., 40., 2., -34.])
        self.main = np.array([1, 1, 1, 1, 1, 0, 1], dtype=bool)
        self.valid = np.ones_like(self.delta, dtype=bool)
        self.w = np.zeros((8, 29))
        self.w[:, [14, 15, 27]] = [9., 15., -0.5]
        self.F = np.arange(40, dtype=float).reshape((8, 5))

    def network(self):
        return common_stations(self.t, self.delta, self.valid, self.main, self.lat)

    def inputs(self):
        a = self.network()
        return design(self.F, self.w, a["I"], a["s"])

    def test_strict_band_and_three_time_intersection(self):
        self.valid[59, 2] = False
        self.delta[36, 6] = np.nan
        self.delta[59, :2] = [1000., 2000.]
        self.delta[36, :2] = [-300., 200.]
        z = self.network()
        np.testing.assert_array_equal(np.flatnonzero(z["common"][0]), [0, 1])
        self.assertEqual(z["count"][0], 2)
        self.assertEqual(z["s"][0], np.tanh(1.))
        self.assertTrue(z["I"][0])

    def test_single_station_fallback_is_not_neutral_observation(self):
        self.delta[60, 2] = np.inf
        self.valid[36, 1] = self.valid[59, 6] = False
        z = self.network()
        self.assertEqual(z["count"][0], 1)
        self.assertFalse(z["I"][0])
        np.testing.assert_array_equal(self.inputs()[0, [5, 9, 10, 11]], np.zeros(4))
        self.delta[60, :2] = [7., -7.]
        self.valid[36, 1] = True
        self.assertTrue(self.network()["I"][0])
        self.assertEqual(self.network()["s"][0], 0.)

    def test_no_future_or_wraparound(self):
        baseline = self.inputs()
        self.delta[64:] -= 150.
        self.valid[65:] = False
        self.w[4:] *= -5
        after = self.inputs()
        np.testing.assert_array_equal(after[:4], baseline[:4])
        self.assertFalse(np.array_equal(after[4:], baseline[4:]))
        self.t = np.arange(24, 32)
        with self.assertRaises(ValueError):
            self.network()

    def test_physical_units_and_nested_columns(self):
        x = self.inputs()
        g, r, p = np.tanh(1.), np.tanh(1.2), np.tanh(-.5)
        s = np.tanh(.55)
        np.testing.assert_allclose(x[:, 5:], np.tile([1., g, r, p, s, s*g, s*p], (8, 1)),
                                   rtol=2e-15, atol=1e-16)
        np.testing.assert_array_equal(columns(x, "F"), self.F)
        np.testing.assert_array_equal(columns(x, "G"), x[:, :9])
        np.testing.assert_array_equal(columns(x, "P"), x)
        self.w[:, [0, 16, 25, 26, 28]] += 1.e5
        np.testing.assert_array_equal(x, self.inputs())
        self.delta[:, :3] -= 50.
        np.testing.assert_array_equal(columns(x, "G"), columns(self.inputs(), "G"))
        self.assertFalse(np.array_equal(x, self.inputs()))

    def test_bad_axes(self):
        with self.assertRaises(ValueError):
            wind_terms(self.w[:, :-1])
        self.w[2, 27] = np.nan
        with self.assertRaises(ValueError):
            self.inputs()
        with self.assertRaises(ValueError):
            design(self.F, self.w, np.zeros(8, bool), np.ones(8))
        self.t[2] += 1
        with self.assertRaises(ValueError):
            self.network()


if __name__ == "__main__":
    unittest.main()
