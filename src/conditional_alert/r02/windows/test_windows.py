"""Purely synthetic checks for the direct first-crossing model."""
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from . import (
    MASS,
    Insufficient,
    Invalid,
    fit,
    fit_pseudo,
    outcomes,
    predict,
    pseudo_raw,
    support,
    transform_pseudo,
    view_x,
)
from .core import audit_mass


def synthetic(n_events=14):
    """Toy clock with one isolated crossing every 80 hours."""
    events = 100 + 80 * np.arange(n_events)
    t = np.arange(61, 1400 - 4)
    t = t[~np.isin(t, (events[:, None] + np.arange(2, 26)).ravel())]
    lead = np.full(len(t), 99, dtype=np.int32)
    for e in events:
        use = (t >= e - 4) & (t <= e + 1)
        lead[use] = e - t[use]
    x = np.random.default_rng(130).normal(size=(len(t), 49)).clip(-8., 8.)
    return x, np.ones_like(t), t, lead


class WindowsTests(unittest.TestCase):
    def test_partition(self):
        leads = np.array([-1, 0, 1, 2, 3, 4, 99])
        self.assertEqual(MASS, ("R", "p0", "E", "F", "remaining"))
        np.testing.assert_array_equal(outcomes(leads), [0, 1, 2, 2, 3, 3, 4])
        for bad in ([-2], [5], [1.5]):
            with self.assertRaises(Invalid):
                outcomes(np.array(bad))

    def test_count_events_instead_of_rows(self):
        for n, status in ((4, "insufficient_events"), (5, "sparse"), (10, "ok")):
            x, year, t, lead = synthetic(n)
            stats = support(year, t, lead)
            self.assertEqual(stats["events"], [n] * 4)
            self.assertEqual(stats["counts"][:4], [n, n, 2 * n, 2 * n])
            self.assertEqual(stats["status"], status)
            if n == 4:
                with self.assertRaises(Insufficient):
                    fit(x, year, t, lead)
        both = support(np.r_[year, year + 1], np.tile(t, 2), np.tile(lead, 2))
        self.assertEqual(both["events"], [20] * 4)
        with self.assertRaises(Invalid):
            support(year, np.zeros_like(t), lead)
        for absent in (0, 99):
            with self.assertRaises(Insufficient):
                fit(x, year, t, np.where(lead == absent, 1, lead))

    def test_views_preserve_column_meaning(self):
        x = np.tile(np.arange(1., 50.) / 10., (5, 1))
        original = x.copy()
        inputs = [*range(25), *range(35, 39)]
        values = [*range(25, 35), *range(39, 43)]
        w = np.zeros_like(x)
        w[:, inputs] = x[:, inputs]
        m = w.copy()
        m[:, 43:] = x[:, 43:]
        noise = -np.tile(np.arange(1., 15.) / 10., (5, 1))
        fake = m.copy()
        fake[:, values] = noise
        for arm, expected in (("W", w), ("M", m), ("S", x), ("N42", fake)):
            actual = view_x(x, arm, noise if arm == "N42" else None)
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse(np.shares_memory(x, actual))
        np.testing.assert_array_equal(x, original)
        with self.assertRaises(Invalid):
            view_x(x[:, :43], "W")
        with self.assertRaises(Invalid):
            view_x(x, "N42", noise[:, :-1])
        with self.assertRaises(Invalid):
            view_x(x, "M", noise)

    def test_pseudo_clock_and_missingness(self):
        t = np.arange(61, 250)
        valid = np.ones((len(t), 14), dtype=bool)
        valid[::5, 7] = False
        valid[:, 1] = False
        raw = pseudo_raw(1, t, valid)
        np.testing.assert_equal(np.isnan(raw), ~valid)
        np.testing.assert_equal(raw[:80], pseudo_raw(1, t[:80], valid[:80]))
        np.testing.assert_equal(raw[::3], pseudo_raw(1, t[::3], valid[::3]))
        self.assertFalse(np.array_equal(raw[:, 0], pseudo_raw(2, t, valid)[:, 0]))
        raw[:80, 2] = 3.
        params = fit_pseudo(raw[:80])
        z = transform_pseudo(raw, params)
        self.assertTrue(np.all(z[:, 1:3] == 0.))
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_allclose(z[:80, 0].mean(), 0., atol=1e-12)
        np.testing.assert_allclose(z[:80, 0].std(), 1., atol=1e-12)
        raw[80:, 0] = 1e6
        other = transform_pseudo(raw, params)
        np.testing.assert_array_equal(z[:80], other[:80])
        self.assertTrue(np.all(other[80:, 0] == 8.))

    def test_reject_invalid_masses(self):
        for row in ([0., 0., 0., 0.], [1., 0., 0., 0., 1.],
                    [0., np.nan, 0., 0., 1.], [-.1, .6, .5, 0., 0.]):
            with self.assertRaises(Invalid):
                audit_mass(np.array([row]))

    def test_fit_and_visible_prediction(self):
        x, year, t, lead = synthetic()
        future = np.random.default_rng(99).normal(size=(64, 49)).clip(-8., 8.)
        with threadpool_limits(limits=1):
            model, stats = fit(x, year, t, lead)
            self.assertEqual(stats["status"], "ok")
            self.assertEqual(model.n_iter_, 56)
            self.assertFalse(model.do_early_stopping_)
            p = predict(model, future)
            self.assertEqual(set(p), {*MASS, "H"})
            np.testing.assert_allclose(sum(p[k] for k in MASS), 1., rtol=0., atol=1e-10)
            np.testing.assert_array_equal(p["H"], p["p0"] + p["E"])
            self.assertTrue(np.all(p["R"] + p["H"] <= 1. + 1e-10))
            future[10:] = 0.
            q = predict(model, future)
            for name in p:
                np.testing.assert_array_equal(p[name][:10], q[name][:10])
            future[0, 0] = np.nan
            with self.assertRaises(Invalid):
                predict(model, future)


if __name__ == "__main__":
    unittest.main()
