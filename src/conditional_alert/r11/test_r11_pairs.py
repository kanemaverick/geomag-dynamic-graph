"""Synthetic tests of event windows, group order, weights, reuse and temporal alignment."""
import unittest
import numpy as np
if __package__:
    from .r11_pairs import year_pairs
else:
    from r11_pairs import year_pairs


class AnnualPairs(unittest.TestCase):
    def setUp(self):
        self.hours = np.array([84, 85, 86, 87, 88, 125, 145, 146, 147, 148, 149,
                               150, 151, 174, 175, 176, 177, 273, 274])
        self.lead = np.array([99]*7+[4, 3, 2, 1, 0, -1]+[99]*6)
        self.x = np.zeros((len(self.hours), 8))
        self.x[:, 0] = 3.
        self.x[[1, 2, 3, 4], 1] = [8., 7., 7., 5.]
        self.x[[5, 6, 9, 10, 13, 14, 15, 16, 17, 18], 0] = [4, 80, 5, 5, 70, 5, 6, 9, 4, 5]

    def rows(self, k, removed=()):
        mask = ~np.isin(self.hours, removed)
        t = self.hours[mask]
        i, j, w, kind = year_pairs(t, self.lead[mask], [150], 300, self.x[mask], k, 19)
        return list(zip(t[i-19], t[j-19], w, kind))

    def test_matched_order(self):
        # j=84 and 274 violate full-window bounds; 174 touches the event at distance 24.
        for mode in ("M", "N"):
            z = self.rows(mode)
            for i in (148, 149):
                rows = [(j, w, k) for t, j, w, k in z if t == i]
                expected = [(88, 1/3, 1), (175, 1/3, 1), (125, 1/3, 1)]
                if mode == "M":
                    expected.insert(0, (150, 1., 0))
                self.assertEqual(rows, expected)

    def test_types(self):
        self.assertEqual([j for _, j, _, _ in self.rows("H")], [150, 177, 85, 86]*2)
        self.assertEqual([j for _, j, _, _ in self.rows("T")], [150, 150])
        self.assertEqual([j for _, j, _, _ in self.rows("E")], [150, 146, 147]*2)
        self.assertEqual([k for _, _, _, k in self.rows("D")], [0, 1, 1, 1, 2, 2]*2)

    def test_absence_does_not_transfer_mass(self):
        self.assertEqual(self.rows("T", [150]), [])
        z = self.rows("E", [146, 150])
        self.assertEqual(z, [(148, 147, 1., 2), (149, 147, 1., 2)])
        self.assertEqual(self.rows("M", [85, 86, 87, 88, 125, 175, 176, 177, 273]),
                         self.rows("T"))

    def test_endpoints(self):
        t = np.array([61, 84, 85, 86, 87, 88, 109, 110, 134, 135, 273, 274])
        lead = np.array([99]*6+[1, 0, 99, 99, 99, 99])
        i, j, w, k = year_pairs(t, lead, [110], 300, np.zeros((12, 2)), "N")
        self.assertEqual(t[j].tolist(), [85, 135, 273])
        self.assertAlmostEqual(w.sum(), 1.)

    def test_empty_and_misaligned(self):
        empty = year_pairs([], [], [], 300, np.zeros((0, 8)))
        self.assertEqual([len(v) for v in empty], [0]*4)
        with self.assertRaises(ValueError):
            year_pairs(self.hours, self.lead[::-1], [150], 300, self.x)
        with self.assertRaises(ValueError):
            year_pairs(self.hours[::-1], self.lead, [150], 300, self.x)


if __name__ == "__main__":
    unittest.main()
