"""Synthetic tests for the one-block substitution."""
import unittest
import numpy as np

from . import raw_main_design


class TestRawMain(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(42)
        self.x = gen.normal(size=(64, 35))
        self.s = gen.normal(size=(64, 14))
        self.r = self.s - self.x[:, :14] / 3.0
        self.mask = gen.uniform(size=self.s.shape) > 0.23
        self.mask[0] = False

    def test_only_main_changes(self):
        z = raw_main_design(self.x, self.s, self.r, self.mask)
        main = np.where(self.mask, np.tanh(self.s / 2), 0.0)
        u = np.where(self.mask, np.tanh(self.r / 2), 0.0)
        g = np.tanh(np.maximum(0.0, self.x[:, 26:27]) / 2)
        old = np.column_stack((np.ones(len(self.x)), self.x, u, u * g))
        np.testing.assert_array_equal(z[:, :36], old[:, :36])
        np.testing.assert_array_equal(z[:, 36:50], main)
        np.testing.assert_array_equal(z[:, 50:], old[:, 50:])
        self.assertFalse(np.array_equal(z[:, 36:50], old[:, 36:50]))
        self.assertFalse(np.array_equal(z[:, 50:], main * g))

    def test_independent_inputs(self):
        x, s, r, mask = self.x, self.s, self.r, self.mask
        z = raw_main_design(x, s, r, mask)
        z_s = raw_main_design(x, s + 1, r, mask)
        z_r = raw_main_design(x, s, r + 1, mask)
        np.testing.assert_array_equal(z[:, 50:], z_s[:, 50:])
        np.testing.assert_array_equal(z[:, :50], z_r[:, :50])
        self.assertTrue((z[x[:, 26] <= 0, 50:] == 0).all())

    def test_missing_and_prefix(self):
        s, r, mask = self.s.copy(), self.r.copy(), self.mask
        s[~mask] = np.nan
        r[~mask] = np.inf
        z = raw_main_design(self.x, s, r, mask)
        self.assertTrue((z[0, 36:] == 0).all())
        for lo in (36, 50):
            self.assertTrue((z[:, lo:lo + 14][~mask] == 0).all())
        np.testing.assert_array_equal(z[:13], raw_main_design(self.x[:13], s[:13], r[:13], mask[:13]))
        s[mask] = np.nan
        with self.assertRaises(ValueError):
            raw_main_design(self.x, s, r, mask)
        with self.assertRaises(ValueError):
            raw_main_design(self.x, self.s, self.r, mask.astype(float))
