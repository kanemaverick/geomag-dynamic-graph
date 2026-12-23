import unittest
from pathlib import Path
import numpy as np
from estimate import metrics, clocks
from replay import accumulate, window_grid
from early import bounds, LIMIT, ORIGIN
from summary import groups_for_summary, bootstrap
from independent import ci


class ReplicationChecks(unittest.TestCase):
    def test_coverage_all_arms_and_signals(self):
        d=np.full((4,2,29,2,3),100)
        stations=np.full(d.shape,14)
        stations[1,1,28,1,2]=9
        stations[2,0,0,0,1]=9
        d[3,0,14,0,2]=0
        masks=groups_for_summary(d,stations)
        np.testing.assert_array_equal(masks["night"][1]&masks["day"][1],[True,False,False,False])

    def test_difference_in_percentage_points(self):
        d=np.full((3,2,29,2,3),1000)
        e=np.full((*d.shape,3),40)
        e[:,0,9:12,0,1]+=30
        e[:,1,9:12,0,1]+=10
        e[:,0,9:12,0,2]+=40
        x=metrics(d,e)
        np.testing.assert_allclose(x[:,0,3,:],-2)
        np.testing.assert_allclose(x[:,1,3,:],0)

    def test_interval_dates(self):
        self.assertEqual(ORIGIN.year,1997)
        self.assertEqual(LIMIT//5,841536)
        self.assertLess(bounds(124)[0],0)
        self.assertEqual(bounds(125)[0],0)
        self.assertEqual(str(clocks(np.array([LIMIT-1]),1997)[0]),"2004-12-31T23:59")
        with self.assertRaises(ValueError):
            window_grid(np.array([[124,300]]),LIMIT)

    def test_month_bridge(self):
        x=np.arange(610.,dtype=float)[:,None]*np.ones((1,12))
        y=np.sin(x*.012+np.arange(12))
        mlt=np.full_like(x,np.nan)
        offset=np.linspace(-170,175,12)
        ends=np.array([576,577,584,610])
        full=accumulate(y,mlt,offset,ends,0)
        chunk=accumulate(y[288:],mlt[288:],offset,ends,288)
        for k in full:
            np.testing.assert_array_equal(full[k],chunk[k])

    def test_month_year_distinction(self):
        x=np.arange(7.)
        months=np.array(["1997-01","1997-01","1997-01","1997-05","1998-01","1998-01","1999-01"],
                       dtype="datetime64[M]")
        self.assertEqual(len(np.unique(months)),4)
        np.testing.assert_allclose(bootstrap(x[:,None],months)[1:,0],ci(x,months),atol=1e-12)


if __name__=="__main__":
    unittest.main()
