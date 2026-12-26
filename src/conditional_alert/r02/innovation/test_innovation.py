"""Deterministic synthetic examples. No data files or network required."""
import unittest

import numpy as np

from . import ARMS, PRIMARY, Prior, design, new_rows, predict, targets, train
from .config import CFG
from .core import objective


def synthetic_year(year=2000):
    """Four disjoint hourly blocks with partly observed responses."""
    start = np.datetime64(str(year), "h")
    hours = np.concatenate([
        np.datetime64(f"{year}-{month:02d}-05T00", "h") + np.arange(288)
        for month in (1, 4, 7, 10)
    ])
    t = (hours - start).astype("timedelta64[h]").astype(np.int64)
    rng = np.random.default_rng(312)
    x = rng.normal(size=(len(t), 49))
    x[:, 25] = 0.6 * x[:, 0] - 0.35 * x[:, 45] + 0.1 * x[:, 25]
    mask = rng.random((len(t), 14)) > 0.1
    mask[:, -1] = False
    return x, mask, year, t, hours


class TestInnovation(unittest.TestCase):
    def test_quarter_prefix_and_same_block(self):
        x, mask, year, t, utc = synthetic_year()
        state = Prior()
        original = new_rows(x, mask, year, t, utc, state=state)
        altered = x.copy()
        altered[576:] *= -2.0
        mask2 = mask.copy()
        mask2[576:] = ~mask2[576:]
        changed = new_rows(altered, mask2, year, t, utc, state=Prior())
        np.testing.assert_array_equal(original[:576], changed[:576])
        self.assertFalse(np.array_equal(original[576:, 49:63], changed[576:, 49:63]))
        # A late observation in Q2 cannot change an earlier Q2 residual.
        altered = x.copy()
        altered[500:576, 25] += 3.0
        changed = new_rows(altered, mask, year, t, utc, state=Prior())
        np.testing.assert_array_equal(original[:500], changed[:500])
        self.assertFalse(np.array_equal(original[576:864, 49], changed[576:864, 49]))
        with self.assertRaisesRegex(ValueError, "quarter"):
            new_rows(x, mask, year, t, utc, state=state)

    def test_ridge_for_one_observed_response(self):
        x, mask, year, t, utc = synthetic_year()
        state = Prior()
        rows = new_rows(x, mask, year, t, utc, state=state)
        np.testing.assert_array_equal(rows[:288, 49:63], rows[:288, 35:49])
        # Solve the first-quarter regression independently for column 25.
        ok = mask[:288, 0]
        u = x[:288, CFG["w"] + CFG["m"]][ok]
        v = x[:288, 25][ok]
        uc = u - u.mean(axis=0)
        weights = np.linalg.solve(
            uc.T @ uc + len(v) * CFG["ridge_mean_l2"] * np.eye(35),
            uc.T @ (v - v.mean()),
        )
        expected = v.mean() + (rows[288:576, :35] - u.mean(axis=0)) @ weights
        residual = np.where(mask[288:576, 0], x[288:576, 25] - expected, 0.0)
        np.testing.assert_allclose(rows[288:576, 49], residual, atol=1e-12, rtol=0.0)
        np.testing.assert_array_equal(state.gram[:, 0, 0], mask.sum(axis=0))
        np.testing.assert_array_equal(state.weights()[:, -1], np.zeros(36))
        for lo in (35, 49, 63):
            self.assertTrue((rows[:, lo:lo + 14][~mask] == 0).all())

    def test_frozen_prediction_and_clock(self):
        state = Prior()
        new_rows(*synthetic_year(), state=state)
        params = state.weights()
        original = params.copy()
        x, mask, year, t, utc = synthetic_year(2001)
        full = new_rows(x, mask, year, t, utc, frozen=params)
        cut = 397
        prefix = new_rows(x[:cut], mask[:cut], year, t[:cut], utc[:cut], frozen=params)
        np.testing.assert_allclose(prefix, full[:cut], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(params, original)
        with self.assertRaisesRegex(ValueError, "UTC"):
            new_rows(x, mask, year, t, utc + 1, frozen=params)
        with self.assertRaisesRegex(ValueError, "one prior"):
            new_rows(x, mask, year, t, utc, state=state, frozen=params)

    def test_nonlinear_interaction_and_controls(self):
        rows = np.zeros((4, 77))
        rows[:, 49] = (1.0, 2.0, 2.0, 8.0)
        rows[:, CFG["w"].index(CFG["drive_slot"])] = (-1.0, 0.0, 2.0, 2.0)
        z = {name: design(rows, name) for name in ARMS}
        self.assertTrue(all(a.shape == (4, 64) for a in z.values()))
        main = z[PRIMARY]
        no_cross = z["innovation_no_interaction"]
        np.testing.assert_array_equal(main[:, :50], no_cross[:, :50])
        self.assertTrue((no_cross[:, 50:] == 0).all())
        self.assertLess(main[1, 36], 2.0 * main[0, 36])
        self.assertEqual(main[1, 50], 0.0)
        self.assertAlmostEqual(main[2, 50], np.tanh(1.0) ** 2)
        self.assertTrue((z["wind"][:, 30:] == 0).all())
        self.assertTrue((z["coverage"][:, 36:] == 0).all())

    def test_target_support_and_newton(self):
        np.testing.assert_array_equal(targets(np.arange(6), np.array([3])), [-1, 3, 3, -1, -1, -1])
        x, mask, year, t, utc = synthetic_year()
        rows = new_rows(x, mask, year, t, utc, state=Prior())
        events = t[24::48]
        ids = targets(t, events)
        y = (ids >= 0).astype(float)
        n_events = len(np.unique(ids[ids >= 0]))
        z = design(rows, PRIMARY)
        beta, info = train(z, y, n_events)
        self.assertLessEqual(info["max_abs_grad"], CFG["gtol"])
        self.assertLess(info["objective"], objective(z, y, np.zeros(64), False))
        probs = predict(rows, PRIMARY, beta)
        self.assertTrue(np.all((probs > 0) & (probs < 1)))
        np.testing.assert_allclose(probs, 1 / (1 + np.exp(-(z @ beta))), atol=1e-12, rtol=0.0)
        for labels, count in ((y, 4), (y * 0, n_events), (np.ones_like(y), n_events)):
            with self.assertRaisesRegex(ValueError, "insufficient_events"):
                train(z, labels, count)

    def test_objective_derivatives(self):
        rows = new_rows(*synthetic_year(), state=Prior())
        z = design(rows[:75], PRIMARY)
        y = (np.arange(len(z)) % 5 == 0).astype(float)
        beta = np.linspace(-0.15, 0.15, 64)
        direction = np.cos(np.arange(64)) / 8.0
        eps = 1e-5
        _, g, h = objective(z, y, beta)
        lp, gp, _ = objective(z, y, beta + eps * direction)
        lm, gm, _ = objective(z, y, beta - eps * direction)
        self.assertAlmostEqual((lp - lm) / (2 * eps), g @ direction, places=9)
        np.testing.assert_allclose((gp - gm) / (2 * eps), h @ direction, atol=1e-9, rtol=0.0)
