"""Cross-check the four interfaces on one known first-passage distribution."""
import unittest

import numpy as np

from conditional_alert.r04.joint_path import early
from conditional_alert.r04.joint_path.features import S
from .path_scale.core import ScaledPaths
from .station_context.core import design
from .tail_head.core import check_mass, negative_loss
from .year_mix.core import count_by_year, pool


class CrossRoute(unittest.TestCase):
    def test_histogram_to_head(self):
        # Exhaust every crossing subset, including equality, then repeat two.
        indices = np.r_[np.arange(16), 0, 4]
        r = np.where((indices[:, None] >> np.arange(4)) & 1, 0., 1.)
        mu = np.array([[-50.] * 4, [-49.] * 4, [-51.] * 4])
        joint = ScaledPaths(r, np.ones_like(r)).forecast(mu, np.ones_like(mu))
        expected = np.ones(16, dtype=np.int64)
        expected[[0, 4]] += 1
        np.testing.assert_array_equal(joint.pattern_counts[0], expected)
        mass = np.array([[8, 4, 3, 1, 2], [0, 0, 0, 0, 18], [18, 0, 0, 0, 0]]) / 18.
        np.testing.assert_array_equal(joint.joint, mass)
        years = np.array([2012, 2013])
        hist, sizes = count_by_year(r, np.repeat(years, [16, 2]), years, mu)
        pooled = pool(hist, sizes, joint.pattern_counts)
        check_mass(mass, pooled.counts, early(pooled.joint))
        np.testing.assert_array_equal(pooled.rates[0], [3 / 16, 1 / 2])
        self.assertLess(pooled.score[0], pooled.mean[0])
        np.testing.assert_array_equal(pooled.score[1:], [0., 0.])

    def test_station_interactions_vanish_at_zero_gate(self):
        x = np.arange(147, dtype=np.float64).reshape(3, 49) / 100.
        x[:, 14] = 0.
        np.testing.assert_array_equal(design(x, "context"), design(x, "additive"))
        x[:, 14] = [-1., 0., 1.]
        change = design(x, "context") - design(x, "additive")
        expected = np.zeros_like(change)
        expected[:, 49 + np.array(S)] = np.tanh(x[:, 14:15] / 2) * x[:, S]
        np.testing.assert_array_equal(change, expected)
        np.testing.assert_array_equal(design(x, "N42", np.zeros((3, 14))), design(x, "M"))

    def test_tail_and_year_roles_of_dispersion(self):
        # log(1 + exp(logit)) is exactly the chosen loss up to round-off.
        losses = np.array([0.125, 0.125, 0.5])
        logits = np.log(np.expm1(losses))
        avg, _ = negative_loss(logits, "average")
        tail, weights = negative_loss(logits, "tail")
        self.assertAlmostEqual(avg, losses.mean())
        self.assertAlmostEqual(tail, np.log(np.exp(2 * losses).mean()) / 2)
        self.assertGreater(tail, avg)
        self.assertGreater(weights[-1], weights[0])
        self.assertAlmostEqual(weights.sum(), 1.)
