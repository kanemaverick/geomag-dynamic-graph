"""Synthetic tests for within-year contrasts."""
import unittest
import numpy as np

if __package__:
    from .rivals import reference_pairs, pair_summary
else:
    from rivals import reference_pairs, pair_summary


class RivalTests(unittest.TestCase):
    def setUp(self):
        self.hours = np.array([84,85,86,87,88,96,116,117,118,119,120,121,144,145,173,174])
        self.lead = np.array([99]*6 + [4,3,2,1,0,-1] + [99]*4)
        score = [10,0,3,1,9,10,6,6,2,2,1,4,10,3,3,10]
        self.x = np.zeros((len(score), 8))
        self.x[np.arange(len(score)), np.arange(len(score)) % 2] = score

    def pairs(self, mode, mask=slice(None), offset=0):
        return reference_pairs(self.hours[mask], self.lead[mask], [120], 200,
                               self.x[mask], mode, offset)

    def test_order_and_weights(self):
        p, q, w, k = self.pairs("D", offset=71)
        np.testing.assert_array_equal(p, np.repeat([79,80],6))
        np.testing.assert_array_equal(self.hours[q-71], [120,86,87,145,116,117]*2)
        np.testing.assert_array_equal(w, [1,1/3,1/3,1/3,1/2,1/2]*2)
        np.testing.assert_array_equal(k, [0,1,1,1,2,2]*2)
        self.assertEqual([a.dtype for a in (p,q,w,k)], ["i8","i8","f8","i1"])

    def test_maximum_and_reuse(self):
        p, q, w, k = self.pairs("H")
        np.testing.assert_array_equal(self.hours[q], [120,88,86,145]*2)
        s = pair_summary(p[k==3],q[k==3],w[k==3])
        self.assertEqual((s["max_reuse"],s["negative_count"]), (2,3))
        self.assertAlmostEqual(s["effective_pairs"],6)
        self.assertAlmostEqual(s["effective_donors"],3)

    def test_exact_day_and_year_edges(self):
        mask = np.isin(self.hours,[84,85,96,118,144,173,174])
        p, q, w, k = self.pairs("M",mask)
        np.testing.assert_array_equal(self.hours[mask][q], [173,85])
        np.testing.assert_array_equal(w, [.5,.5])
        np.testing.assert_array_equal(k,[1,1])
        self.assertEqual(len(self.pairs("T",mask)[0]),0)

    def test_missing_categories(self):
        mask = np.isin(self.hours,[117,119])
        for method in ("D","E"):
            p, q, w, k = self.pairs(method,mask)
            self.assertEqual((p.tolist(),q.tolist(),w.tolist(),k.tolist()),([1],[0],[1.],[2]))
        self.assertEqual(pair_summary(*self.pairs("H",mask)[:3])["effective_pairs"],0.)

    def test_full_calendar_even_when_events_not_selected(self):
        t = [90,112,115,148,150,180]
        p,q,w,k = reference_pairs(t,[-1,99,99,2,0,99],[89,150],220,np.zeros((6,2)))
        np.testing.assert_array_equal(np.array(t)[q], [150,115,180])
        np.testing.assert_array_equal(w,[1.,.5,.5])

    def test_invalid_lead_clock_and_weights(self):
        self.lead[8] = 1
        with self.assertRaises(ValueError):
            self.pairs("D")
        with self.assertRaises(ValueError):
            reference_pairs([99,98],[99,99],[],200,np.zeros((2,2)))
        with self.assertRaises(ValueError):
            pair_summary([1],[1],[1.])
        with self.assertRaises(ValueError):
            pair_summary([0],[1],[0.])


if __name__ == "__main__":
    unittest.main()
