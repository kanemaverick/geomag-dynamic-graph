"""Synthetic fixtures only. These tests run offline."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import compare
import scalar
import version
import numpy as np


class TestAudit(unittest.TestCase):
    def test_signed_round(self):
        n=np.array([2,2,2,2,60,60,60,0])
        sums=np.array([1,5,-1,-5,-149,-150,-151,0])
        actual=compare.exact_round(sums,n)
        np.testing.assert_array_equal(actual,[1,3,-1,-3,-2,-3,-3,99999])
        self.assertIsNone(scalar.reduce_ae([99999]*60))
        self.assertEqual(scalar.reduce_ae([99999,-2,-3]),-3)

    def test_metrics(self):
        a=np.array([2.,6.,9.,np.nan,3.,8.])
        b=np.array([2.,7.,8.,6.,7.,np.nan])
        m=compare.diff_metrics(a,b)
        self.assertEqual((m["compared"],m["exact"],m["unequal"],m["abs_gt_1"],m["max_abs_nT"]),
                         (4,1,3,1,4.))
        self.assertEqual((m["omni_minus_kyoto_p1"],m["omni_minus_kyoto_m1"]),(1,1))
        with self.assertRaises(ValueError):
            compare.diff_metrics(np.array([np.nan]),np.array([1.]))

    def test_labels(self):
        row=b"AEALAOAU    080229E23AE PRVAE/E02 "+b"     1"*61
        self.assertEqual(compare.check_wdc(row,b"08022923",b"AE"),"PRVAE/E02")
        for invalid in (row[:-1],row.replace(b"E23",b"U23"),row.replace(b"E23",b"E22"),
                        row.replace(b"AE PRV",b"AL PRV"),row.replace(b"PRV",b"BAD")):
            with self.assertRaises(ValueError):
                compare.check_wdc(invalid,b"08022923",b"AE")
        self.assertEqual(compare.expected(2000),8784)
        self.assertEqual(compare.expected(1999),8760)

    def test_wdc_missing(self):
        with tempfile.TemporaryDirectory() as d, patch.object(compare,"expected",return_value=1):
            path=Path(d)/"fixture"
            rows=[]
            for symbol in ("AO","AL","AU","AE"):
                vals=([99999]*61 if symbol=="AU" else [2,3]+[99999]*58+[3])
                rows.append(f"AEALAOAU    080101{symbol[-1]}00{symbol} PRVAE/E02 "+
                            "".join(f"{x:6d}" for x in vals))
            path.write_text("\n".join(rows)+"\n")
            a,_=compare.kyoto(path,2008,compare.sha(path))
            self.assertTrue(np.isnan(a["AU"]["wdc"][0]))
            self.assertTrue(np.isnan(a["AU"]["recalc"][0]))
            self.assertEqual(a["AE"]["count"][0],2)
            self.assertEqual(a["AE"]["recalc"][0],3)
            with self.assertRaises(ValueError):
                compare.kyoto(path,2008,"broken hash")
            path.write_text("\n".join(rows+[rows[0]])+"\n")
            with self.assertRaises(ValueError):
                compare.kyoto(path,2008,compare.sha(path))

    def test_shift(self):
        rec=dict(omni=np.arange(9.),wdc=np.arange(9.))
        out=compare.shifts("example","AE",rec)
        self.assertEqual([(r["compared"],r["exact"]) for r in out],[(8,0),(9,9),(8,0)])

    def test_version(self):
        with tempfile.TemporaryDirectory() as d, patch.object(version,"expected",return_value=1):
            path=Path(d)/"codes"
            lines=[f"2008-01-01T00:{m:02d}:00Z,10" for m in range(60)]
            path.write_text("\n".join(lines))
            self.assertEqual(version.verify(path,2008),{"10":60})
            path.write_text("\n".join(lines[:-1]+[lines[0]]))
            with self.assertRaises(ValueError):
                version.verify(path,2008)


if __name__=="__main__":
    unittest.main()
