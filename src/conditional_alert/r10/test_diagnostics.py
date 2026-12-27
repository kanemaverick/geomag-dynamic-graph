"""Synthetic boundary tests for retrospective diagnostics."""
import unittest
if __package__:
    from . import diagnostics as d
else:
    import diagnostics as d


class TestDiagnostics(unittest.TestCase):
    def test_tied_zero(self):
        x = d.offline_rank(range(61, 110), [True]*49, [0.]*49)
        self.assertEqual(x, dict(hours=list(range(61, 109, 3)),
                                 cutoff=0., tied=49, selected_tied=16))

    def test_separation_and_masks(self):
        x = d.offline_rank(range(9), [True]*8+[False],
                           [1, 2, 1, 1, 5, 2, 3, float("nan"), 6], 2)
        self.assertEqual(x, dict(hours=[1, 4], cutoff=2., tied=2, selected_tied=1))

    def test_incomplete(self):
        for t in ([3, 5], [3, 4]):
            with self.assertRaises(ValueError):
                d.offline_rank(t, [True]*2, [1, 1], 2)

    def test_false_calendar(self):
        hours = [21, 39, 42, 63, 80, 105, 121, 175, 176]
        events = [20, 45, 70, 104, 129]
        self.assertEqual(list(d.false_bins(hours, events, 200).values()),
                         ["previous", "next3_6", "next3_6", "next7_24", "next7_24",
                          "previous", "next7_24", "none24", "short"])

    def test_same_hour(self):
        z = d.partition({5: "short", 2: "none24"}, {5: "short", 3: "none24"})
        self.assertEqual((z["same_short"], z["new_none24"], z["removed_none24"]), (1, 1, 1))
        self.assertEqual(sum(z.values()), 3)
        with self.assertRaises(ValueError):
            d.partition({4: "none24"}, {4: "short"})

    def test_end_and_invalid(self):
        self.assertEqual(d.false_bins([75], [99], 100)[75], "next7_24")
        self.assertEqual(d.false_bins([90], [99], 100)[90], "next7_24")
        for t in (78, 79, 80):
            with self.assertRaises(ValueError):
                d.false_bins([t], [80], 100)


if __name__ == "__main__":
    unittest.main()
