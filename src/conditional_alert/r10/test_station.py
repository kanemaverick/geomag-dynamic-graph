"""Deterministic synthetic tests for the matched-time station designs."""
import unittest
import numpy as np

if __package__:
    from . import station as ta
else:
    import station as ta


def sample(n=9):
    t = np.arange(61, 61+n, dtype=np.int32)
    main = np.array([True, True, True, True, True, False])
    lat = np.array([-39.99, 0., 10., 40., -40., 20.])
    d = np.full((n+63, len(lat)), -1.e6)
    d[:, :3] = [-10., -4., 9.]
    d[0] = np.nan
    d[59, :3] = [3., 12., 1.]
    d[36, :3] = [8., 4., -12.]
    v = np.isfinite(d)
    f = np.arange(n*5, dtype=np.float64).reshape(n, 5)
    w = np.zeros((n, 29))
    w[:, [14, 15, 27]] = [3., 15., -1.]
    return f, w, t, d, v, main, lat


class TimingTests(unittest.TestCase):
    def test_exact_design_and_edges(self):
        data = sample()
        f, w, t, d, v, main, lat = data
        original = [a.copy() for a in data]
        G, views, m = ta.designs(*data)
        self.assertEqual(list(views), [0, 1, 24])
        np.testing.assert_array_equal(m["h"], t-1)
        np.testing.assert_array_equal(m["count"], np.full(len(t), 3))
        np.testing.assert_array_equal(m["common"][0], [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(G[:, :5], f)
        expected = [1., np.tanh(1.), np.tanh(-.6), np.tanh(-1.)]
        np.testing.assert_allclose(G[:, 5:], np.tile(expected, (len(t), 1)), atol=1e-15, rtol=0.)
        for lag, value in ((0, .4), (1, -.3), (24, -.4)):
            x = views[lag]
            self.assertEqual(x.shape, (len(t), 12))
            self.assertTrue(x.flags.c_contiguous and x.dtype == np.float64)
            np.testing.assert_array_equal(x[:, :9].view(np.uint64), G.view(np.uint64))
            np.testing.assert_allclose(x[0, 9:], np.tanh(value)*np.array([1., expected[1], expected[3]]),
                                       atol=1e-15, rtol=0.)
        for old, new in zip(original, data):
            np.testing.assert_array_equal(old, new)

    def test_all_512_three_station_masks(self):
        f, w, t, d, v, main, lat = sample(1)
        roles = [60, 59, 36]
        for bits in range(512):
            mask = ((bits >> np.arange(9)) & 1).astype(bool).reshape(3, 3)
            v[roles, :3] = mask
            use = [i for i in range(3) if all(mask[j, i] for j in range(3))]
            out = ta.signals(t, d, v, main, lat)
            self.assertEqual(out["count"].item(), len(use))
            self.assertEqual(out["I"].item(), len(use) >= 2)
            self.assertEqual(np.flatnonzero(out["common"][0]).tolist(), use)
            expected = []
            for h in roles:
                values = sorted(d[h, i] for i in use)
                expected.append(np.tanh(-.05*(values[0]+values[1])) if len(use) == 2 else
                                np.tanh(-values[1]/10.) if len(use) == 3 else 0.)
            np.testing.assert_allclose(out["s"][0], expected, atol=1e-15, rtol=0.)

    def test_intersection_not_separate_counts(self):
        data = sample(1)
        v = data[4]
        v[60, 0] = v[59, 1] = v[36, 2] = False
        G, views, m = ta.designs(*data)
        self.assertEqual(m["count"][0], 0)
        self.assertFalse(m["I"][0])
        self.assertEqual(G[0, 5], 0.)
        for x in views.values():
            self.assertFalse(x[:, 9:].view(np.uint64).any())
        v[:] = False
        G, views, m = ta.designs(*data)
        self.assertFalse(m["I"].any() or m["s"].any())

    def test_nonfinite_mask_and_common_donors(self):
        data = sample(1)
        d, v = data[3:5]
        for bad in (np.nan, np.inf, -np.inf):
            d[36, 2] = bad
            m = ta.signals(*data[2:])
            self.assertTrue(m["I"][0])
            self.assertEqual(m["count"][0], 2)
            np.testing.assert_array_equal(m["s"][0], np.tanh([.7, -.75, -.6]))
        v[60, 1] = False
        self.assertFalse(ta.signals(*data[2:])["I"][0])

    def test_equal_values_and_zero_is_ready(self):
        data = sample()
        d = data[3]
        d[1:, :3] = 0.
        G, views, m = ta.designs(*data)
        self.assertTrue(m["I"].all())
        self.assertFalse(m["s"].any())
        for x in views.values():
            np.testing.assert_array_equal(x, views[0])

    def test_prefix_and_owner_time(self):
        data = sample()
        G, views, m = ta.designs(*data)
        f, w, t, d, v, main, lat = data
        for i in range(1, len(t)):
            args = [x.copy() for x in data]
            args[0][i:] = 99.
            args[1][i:] = -99.
            args[3][t[i-1]:] = -123.
            args[4][t[i-1]:] = False
            gs, xs, info = ta.designs(*args)
            np.testing.assert_array_equal(gs[:i], G[:i])
            for lag in views:
                np.testing.assert_array_equal(xs[lag][:i], views[lag][:i])
            np.testing.assert_array_equal(info["common"][:i], m["common"][:i])
        for lag in views:
            new = d.copy()
            new[60-lag, :3] += 15.
            gs, xs, info = ta.designs(f, w, t, new, v, main, lat)
            for k in views:
                self.assertEqual(np.array_equal(views[k][0], xs[k][0]), k != lag)
            np.testing.assert_array_equal(G, gs)

    def test_oldest_offset_and_invalid_clock(self):
        f, w, t, d, v, main, lat = sample(1)
        x = ta.signals(np.array([26]), d, v, main, lat)
        self.assertTrue(x["I"].all())
        for bad in ([25], [61, 63], [61, 61], [61.], [len(d)+1], []):
            with self.assertRaises(ValueError):
                ta.signals(np.array(bad), d, v, main, lat)
        with self.assertRaises(ValueError):
            ta.signals(t, d, v.astype(float), main, lat)
        with self.assertRaises(ValueError):
            ta.context(f, np.zeros((1, 49)), np.array([True]))
        with self.assertRaises(ValueError):
            ta.append_signal(np.zeros((1, 9)), np.array([.1]))

    def test_matched_family(self):
        f, w, t, d, v, main, lat = sample()
        fm = f + 2.
        views, meta = ta.all_views(f, fm, w, t, d, v, main, lat)
        self.assertEqual(list(views), ["P", "G", "L", "T", "PM", "GM"])
        self.assertEqual(len(ta.PAIRS), 6)
        for k, x in views.items():
            ref = views["GM"] if k.endswith("M") else views["G"]
            self.assertEqual(x.shape[1], 9 if k.startswith("G") else 12)
            np.testing.assert_array_equal(x[:, :9], ref)
            np.testing.assert_array_equal(x[:, :5], fm if k.endswith("M") else f)
        np.testing.assert_array_equal(views["PM"][:, 5:], views["P"][:, 5:])
        for j, k in enumerate(("P", "L", "T")):
            np.testing.assert_array_equal(views[k][:, 9], meta["s"][:, j])
        same, _ = ta.all_views(f, f, w, t, d, v, main, lat)
        np.testing.assert_array_equal(same["P"], same["PM"])
        np.testing.assert_array_equal(same["G"], same["GM"])

    def test_chunk_boundary(self):
        f, w, t, d, v, main, lat = sample(1026)
        d[1:, :3] += (np.arange(1, len(d)) % 19)[:, None]
        v[571, :2] = False
        full = ta.signals(t, d, v, main, lat)
        for i in (0, 510, 511, 512, 513, 514, 1024, 1025):
            single = ta.signals(t[i:i+1], d, v, main, lat)
            for k in full:
                np.testing.assert_array_equal(full[k][i], single[k][0])


if __name__ == "__main__":
    unittest.main()
