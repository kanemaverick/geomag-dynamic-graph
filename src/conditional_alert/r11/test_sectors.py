"""Independent, synthetic checks of identity, coverage, timing, spatial order and signs."""
import unittest
import numpy as np
if __package__:
    from . import sectors as s
else:
    import sectors as s


class SectorTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(61, 143)
        self.x = np.arange(8 * len(self.t), dtype=np.float64).reshape(-1, 8)
        self.lon = np.repeat([0., 90., 180., 270.], [2, 3, 4, 5])
        self.main = np.ones(14, bool)
        self.lat = np.zeros(14)
        self.d = np.random.default_rng(411).normal(0., 10., (145, 14))
        self.v = np.ones_like(self.d, bool)

    def views(self, block=256):
        return s.all_views(self.x, self.t, self.d, self.v, self.main, self.lat, self.lon, block)

    def test_longitude(self):
        lon = [0., 89.99, 90., 180., 270., 360., -90., -181., 720., 10., 10., 10.]
        lat = np.zeros(len(lon))
        lat[-3:] = [-40., 40., 39.9]
        main = np.ones(len(lon), bool)
        main[-1] = False
        self.assertEqual(s.groups(main, lat, lon).tolist(), [0, 0, 1, 2, 3, 0, 3, 1, 0, -1, -1, -1])

    def test_fixed_denominator_and_common_identity(self):
        # All snapshots have two stations in sector 1. Only one survives the intersection.
        self.v[60, 2] = self.v[59, 3] = self.v[36, 2] = False
        v, meta = self.views()
        self.assertEqual(meta["count"][0].tolist(), [2, 1, 4, 5])
        np.testing.assert_array_equal(v["C"][0, 8:], [0., 1., 1/3, 1., 1.])
        for a in ("B", "S", "L", "Y24"):
            self.assertFalse(v[a][0, 13:].any())
        self.assertTrue(meta["I"][2])

    def test_empty_sector(self):
        self.main[-5:] = False
        v, meta = self.views()
        self.assertFalse(meta["I"].any())
        self.assertFalse(meta["signal"].any())
        np.testing.assert_array_equal(v["C"][0, 8:], [0., 1., 1., 1., 0.])

    def test_equal_region_weights_and_signed_minimum(self):
        z = np.array([-.6, -.2, .4, .8])
        self.d[60] = -10. * np.arctanh(np.repeat(z, [2, 3, 4, 5]))
        self.d[59] = 0.
        self.d[36] = -10.
        v, m = self.views()
        np.testing.assert_allclose(v["S"][0, 13:], [z.mean(), z.std(), -.6], atol=1e-15)
        np.testing.assert_array_equal(v["L"][0, 13:], 0.)
        np.testing.assert_allclose(v["Y24"][0, 13:], [np.tanh(1.), 0., np.tanh(1.)])
        self.assertTrue(m["I"][0])
        self.assertEqual(tuple(v), s.ARMS)
        for k, x in v.items():
            self.assertEqual(x.shape[1], s.WIDTHS[k])
            np.testing.assert_array_equal(x[:, :8], self.x)
            if k != "M":
                np.testing.assert_array_equal(x[:, :13], v["C"])
        np.testing.assert_array_equal(v["B"], v["S"][:, :14])

    def test_nonfinite_or_invalid(self):
        self.d[36, 2] = np.inf
        self.d[59, 5] = np.nan
        self.v[60, -1] = False
        self.d[60, -1] = 123456.
        v, m = self.views()
        self.assertTrue(m["I"][0])
        self.assertEqual(m["count"][0].tolist(), [2, 2, 3, 4])
        self.d[60, -1] = -98765.
        for k, x in self.views()[0].items():
            np.testing.assert_array_equal(x, v[k])

    def test_exhaustive_readiness(self):
        self.lon = np.repeat(np.arange(4) * 90., 2)
        self.lat = np.zeros(8)
        self.main = np.ones(8, bool)
        for bits in range(256):
            row = (bits & (1 << np.arange(8))) != 0
            d = self.d[:, :8]
            valid = np.ones_like(d, bool)
            valid[36] = row
            m = s.station_terms([61], d, valid, self.main, self.lat, self.lon)
            self.assertEqual(m["I"][0], bits == 255)
            np.testing.assert_array_equal(m["coverage"][0], row.reshape(4, 2).mean(axis=1))

    def test_scalar_reference(self):
        self.v[::4, 3] = self.v[::7, 7] = self.v[::11, 0] = False
        self.d[::3, 11] = np.nan
        v, m = self.views(7)
        for i, t in enumerate(self.t):
            hours = [t-1, t-2, t-25]
            idx = [[j for j in range(len(self.lon)) if self.lon[j] == k * 90.
                    and all(self.v[h, j] and np.isfinite(self.d[h, j]) for h in hours)] for k in range(4)]
            self.assertEqual(m["count"][i].tolist(), list(map(len, idx)))
            for arm, h in zip(("S", "L", "Y24"), hours):
                ans = np.zeros(3)
                if min(map(len, idx)) >= 2:
                    z = [np.tanh(-np.median(self.d[h, ids]) / 10.) for ids in idx]
                    ans[:] = np.mean(z), np.std(z), min(z)
                np.testing.assert_allclose(v[arm][i, 13:], ans, rtol=0., atol=1e-15)

    def test_causal_prefix(self):
        v, m = self.views(1)
        self.d[self.t[18]:] *= -7.
        after, proof = self.views()
        for k in v:
            np.testing.assert_array_equal(v[k][:19], after[k][:19])
        for field in ("I", "coverage", "common", "count"):
            np.testing.assert_array_equal(m[field], proof[field])
        for k, onset in (("S", 19), ("L", 20), ("Y24", 43)):
            self.assertEqual(np.flatnonzero((v[k] != after[k]).any(axis=1))[0], onset)

    def test_nonconforming(self):
        for t in (np.array([25]), np.array([61, 63]), np.array([145]), np.array([61.])):
            with self.assertRaises(ValueError):
                s.station_terms(t, self.d, self.v, self.main, self.lat, self.lon)
        self.x = self.x[:-1]
        with self.assertRaises(ValueError):
            self.views()


if __name__ == "__main__":
    unittest.main()
