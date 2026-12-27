"""Small diagnostic cases. No observations."""
import unittest
if __package__:
    from .rank_trace import compare, trace
else:
    from rank_trace import compare, trace


class RankTests(unittest.TestCase):
    def test_tied_whole_group(self):
        q = trace({1: 9., 2: 8., 4: 8., 6: 0.}, [5], {1, 2, 4}, {1, 4})[5]
        self.assertEqual((q["r"], q["last"], q["margin"]), (2, 3, 1))
        self.assertEqual(q["issued"], (4,))
        with self.assertRaises(ValueError):
            trace({1: 9., 2: 8., 4: 8.}, [5], {1, 4}, {1, 4})

    def test_no_opportunity(self):
        z = trace({9: 2.}, [8], set(), set())[8]
        self.assertEqual((z["score"], z["r"], z["last"]), (None, None, None))
        self.assertEqual(compare(z, z)["at_reference_k"], "none")

    def test_nonpositive_or_disabled(self):
        q = trace({3: -2., 4: 0., 8: 2.}, [5], {8}, {8})[5]
        self.assertEqual((q["r"], q["raw"]), (2, ()))
        z = trace({3: 1.}, [5], set(), set())[5]
        self.assertEqual((z["r"], z["margin"]), (1, -1))
        with self.assertRaises(ValueError):
            trace({4: 0.}, [5], {4}, {4})

    def test_first_alert_controls_the_clock(self):
        z = trace({3: 2., 4: 1., 5: 1., 6: 1.}, [6], {3, 4, 5, 6}, {3, 6})[6]
        self.assertEqual(z["blocks"], ((4, 3), (5, 3)))
        self.assertEqual(z["issued"], ())

    def test_reference_crossing_and_differences(self):
        q = trace({2: 2., 3: 2., 7: 1.}, [4], {2, 3}, {2})[4]
        r = trace({2: 1., 3: 1., 7: 2.}, [4], {7}, {7})[4]
        self.assertEqual(compare(q, r), dict(delta_k=1, rank_gain=1,
                                            delta_margin=2, at_reference_k="straddles"))
        self.assertEqual(compare(q, q)["at_reference_k"], "inside")
        self.assertEqual(compare(r, r)["at_reference_k"], "outside")

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            trace({4: float('nan')}, [5], set(), set())
        with self.assertRaises(ValueError):
            trace({4: 1., 5: 2.}, [6], {4}, {4})
        with self.assertRaises(ValueError):
            trace({4: 1., 5: 2.}, [6], {4, 5}, {4, 5})


if __name__ == "__main__":
    unittest.main()
