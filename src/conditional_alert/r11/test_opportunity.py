"""Synthetic timing and retrospective ranking."""
import unittest
if __package__:
    from .opportunity import early_state, offline_rank, within_event
else:
    from opportunity import early_state, offline_rank, within_event


class TimingChecks(unittest.TestCase):
    def test_equal_and_missing(self):
        self.assertIsNone(within_event(12, {10: .9, 11: .2}))
        self.assertIsNone(within_event(12, {12: .9}))
        self.assertEqual(within_event(12, {10: .9, 11: .2, 12: .9}), "equal")
        self.assertEqual(within_event(12, {10: .9, 11: .2, 12: .8}), "higher")
        self.assertEqual(within_event(12, {11: .2, 12: .8}), "lower")
        with self.assertRaises(ValueError):
            within_event(12, {10: .6, 12: float("nan")})

    def test_four_outcomes(self):
        ok = {8, 9, 10, 11, 12}
        self.assertEqual(early_state(12, {12}, {12}, {12}), "no_chance")
        self.assertEqual(early_state(12, ok, {9, 12}, {9, 12}), "no_trigger")
        self.assertEqual(early_state(12, ok, {9, 10, 11, 12}, {9, 12}), "blocked")
        self.assertEqual(early_state(12, ok, {8, 10, 11}, {8, 11}), "early")
        with self.assertRaises(ValueError):
            early_state(12, ok, {8, 11}, {8})

    def test_rank_includes_zero(self):
        top = offline_rank(range(8), [1]*8, [0.]*8, 3)
        self.assertEqual(top, dict(hours=[0, 3, 6], tied=8, selected_tied=3, cutoff=0.))
        with self.assertRaises(ValueError):
            offline_rank(range(8), [1]*8, [0.]*8, 4)
