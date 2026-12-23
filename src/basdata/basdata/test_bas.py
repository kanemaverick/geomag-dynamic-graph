"""Small synthetic regression tests. Run with python -m unittest discover -s basdata."""
import unittest
import numpy as np

from bas import (AE_CODES, DST_CODES, N_BINS, aggregate, check_grid, coords, select,
                 station_keys, station_stats, verify_time_indices)
from omni import parse_row, WIDTHS


class TestBas(unittest.TestCase):
    def test_leap_boundary_and_index(self):
        times = np.array([[2000, 1, 31, 0, 2, 0], [2000, 2, 1, 0, 2, 0],
                          [2000, 2, 29, 23, 57, 0], [2000, 3, 1, 0, 2, 0]])
        idx = np.array([0, 288, 30*288-1, 30*288])*N_BINS+1
        tick, cell, days = verify_time_indices("200002", times, idx)
        self.assertEqual(days, 29)
        np.testing.assert_array_equal((tick//288), [0, 1, 29, 30])
        np.testing.assert_array_equal(cell, [0]*4)
        times[0, 5] = 1
        with self.assertRaises(ValueError):
            verify_time_indices("200002", times, idx)
        with self.assertRaises(ValueError):
            verify_time_indices("200002", times, idx[::-1])

    def test_duplicate_stations(self):
        for codes in [[b"ABK", b"ABK"], [b"   ", b"A1B"], [b"ABC", b"Z?K"]]:
            with self.assertRaises(ValueError):
                station_keys(np.array(codes), np.array([3, 3]), "200101")
        names, _ = station_keys(np.array([b"CY0", b"CY0"]), np.array([3, 4]), "200101")
        self.assertEqual(names, ["CY0"])

    def test_grid(self):
        g = np.full((2, N_BINS), np.nan)
        check_grid(g, np.array([3, 3]), np.array([20, 20]), np.array([1, 1]), "200201")
        with self.assertRaises(ValueError):
            check_grid(g, np.array([3]), np.array([20]), np.array([2]), "200202")

    def test_threshold_and_midnight(self):
        x = np.arange(15.)
        count, B, mlt, used = aggregate(np.zeros(15, int), (x >= 8).astype(int), [x, x*2, -x],
                                        np.array([359, 1]*4+[0]*7), 3, 1)
        np.testing.assert_array_equal(count, [[8, 7, 0]])
        np.testing.assert_allclose(B[0, 0], [3.5, 7, -3.5])
        self.assertTrue(np.isnan(B[0, 1:]).all() and np.isnan(mlt[0, 1:]).all())
        self.assertAlmostEqual(mlt[0, 0], 0.)
        np.testing.assert_array_equal(used, x < 8)

    def test_training_coords(self):
        grid = np.full((2, N_BINS), np.nan)
        grid[0, :2] = [22, 20]
        tick = np.array([0, 1, 2])
        votes, angles = station_stats(np.array([True, True, False]), np.array([0, 1, 1]),
                                     np.array([0, 0, 0]), np.array([359.5, 2.75, 90]), tick, 1)
        stat = coords({"XXX": votes[0]}, {"XXX": angles[0]}, grid, ["XXX"])
        self.assertAlmostEqual(stat["mlat"][0], 69)
        self.assertAlmostEqual(stat["mlt_offset_deg"][0], 0.)

    def test_exclusion_tie_and_cap(self):
        src = dict.fromkeys(AE_CODES | DST_CODES, 999)
        src.update({f"Z{i:02d}": 70 for i in range(90)})
        src.update({"AAA": 0, "BBB": 80})
        self.assertEqual(select(src), ["BBB"] + [f"Z{i:02d}" for i in range(67)])


class TestOmni(unittest.TestCase):
    def test_columns_fill_and_time(self):
        words = ["0"]*55
        def row():
            return "".join(str(w).rjust(width) for w, width in zip(words, WIDTHS))
        words[:3] = [2000, 60, 3]
        example = {15: 88.1, 17: -3.9, 24: 5, 25: 400, 29: 2.4, 41: -70, 42: 300, 53: -200, 54: 100}
        for k, x in example.items():
            words[k-1] = x
        idx = 59*24+3
        self.assertEqual(parse_row(row(), 2000, idx), [-3.9, 400, 5, 2.4, -70, 300, -200, 100])
        with self.assertRaises(ValueError):
            parse_row(row(), 2000, idx+1)
        for k, fill in zip(sorted(set(example)-{15}), [999.9, 999.9, 9999, 99.99, 99999, 9999, 99999, 99999]):
            words[k-1] = fill
        self.assertTrue(np.isnan(parse_row(row(), 2000, idx)).all())
        words[1:3] = [59, 27]
        with self.assertRaises(ValueError):
            parse_row(row(), 2000, idx)


if __name__ == "__main__":
    unittest.main()
