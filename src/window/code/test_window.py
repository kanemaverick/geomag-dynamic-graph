"""Small, synthetic, offline tests. No original records needed."""
import unittest

import decompose as d
import numpy as np


class WindowTests(unittest.TestCase):
    def test_nine_common_core_and_ten_in_both_originals(self):
        x = np.arange(13, dtype=float)
        block = np.stack((x, 2*x, -x), axis=1)
        block[2, 0] = block[5, 1] = np.nan
        graphs = d.four_graphs(block, audit=True)
        for valid, edge in graphs:
            self.assertEqual(valid.sum(), 3)
            self.assertEqual(edge.sum(), 1)
        block[6, 0] = np.nan
        self.assertEqual(d.counts(d.four_graphs(block, audit=True))["p_shared"], 2)

    def test_degenerate_core_and_changed_denominator(self):
        x = np.arange(13, dtype=float)
        step = np.zeros_like(x)
        step[[0, -1]] = [-4, 3]
        partial = x.copy()
        partial[[0, 1, 3]] = np.nan
        block = np.column_stack([x, 2*x, step, partial])
        r = d.counts(d.four_graphs(block, audit=True))
        self.assertEqual((r["p_old"], r["p_new"], r["p_intersection"]), (3, 6, 3))
        self.assertEqual((r["drop_core"], r["drop_union"], r["p_shared"]), (2, 0, 1))

    def test_reversing_sample_order_swaps_signed_roles(self):
        x = np.arange(13, dtype=float)
        block = np.column_stack((x, x, -x, x))
        block[-1, 3] = -100
        block[[0, 4, 8], 2] = np.nan
        def calc(a):
            return d.terms(d.counts(d.four_graphs(a, audit=True)))
        fwd, rev = calc(block), calc(block[::-1])
        for a, b in zip("IJRO", "OJRI"):
            self.assertEqual(fwd[a], -rev[b])
        self.assertNotEqual(fwd["R"], 0)

    def test_half_ties_and_overlapping_flags(self):
        r = dict(p_old=10, p_new=10, e_old=3, e_new=5, p_intersection=10,
                 p_shared=10, e_u=3, e_v=5, e_0=4, e_uv=4)
        tied = d.terms(r)
        self.assertEqual(tied["I"], tied["O"])
        self.assertEqual((tied["I_gt_O"], tied["I_gt_half"], tied["O_gt_half"]), (0, 0, 0))
        r.update(p_old=20, p_new=20, e_old=8, e_new=9)
        both = d.terms(r)
        self.assertEqual((both["I_gt_half"], both["O_gt_half"], both["abs_R_gt_half"]), (1, 1, 1))

    def test_no_silent_empty_denominator(self):
        graph = d.four_graphs(np.ones((13, 5)), audit=True)
        with self.assertRaises(ValueError):
            d.terms(d.counts(graph))

    def test_reuse_only_adjacent_windows(self):
        rng = np.random.default_rng(558)
        block = rng.normal(size=(14, 15))
        block[rng.uniform(size=block.shape) < .08] = np.nan
        previous = d.four_graphs(block[:13])[1]
        shared = d.four_graphs(block[1:], old=previous, audit=True)
        self.assertEqual(d.counts(shared), d.counts(d.four_graphs(block[1:])))


if __name__ == "__main__":
    unittest.main()
