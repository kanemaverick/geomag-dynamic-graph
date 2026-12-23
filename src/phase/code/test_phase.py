"""Synthetic checks plus independent, count-only reproduction of event arithmetic and CIs."""
from fractions import Fraction
from itertools import combinations
from math import floor
import sys
import unittest

import compute as c
import replay as r
import numpy as np

DELIVERED = "--delivered" in sys.argv
if DELIVERED:
    sys.argv.remove("--delivered")


class PhaseTest(unittest.TestCase):
    def test_in_phase_and_opposite(self):
        # r(k)=cos(pi*k/6) or its negative, so exactly three lags exceed 0.7.
        x = np.cos(np.arange(12)*np.pi/6)
        for sign, shifts in [(1, [0,1,11]), (-1,[5,6,7])]:
            win = np.column_stack([x,sign*x])
            counts = c.phase_counts(win)[4]
            self.assertEqual([k for k,hits in enumerate(counts) if hits],shifts)
            row,_ = c.count(win,(2,1,int(sign==1),float(sign==1)))
            self.assertEqual(row["E"],.25)
            self.assertEqual(row["D0_minus_E"],.75 if sign==1 else -.25)

    def test_asymmetric_shift_and_zero_included(self):
        x = np.zeros(12)
        x[2] = 1
        win = np.column_stack((x,np.roll(x,3)))
        counts = c.phase_counts(win)[4]
        self.assertEqual(counts,[int(k==9) for k in range(12)])
        self.assertEqual(c.phase_counts(np.column_stack((x,x)))[4],[1]+[0]*11)

    def test_exhaustive_independent_station_shifts(self):
        x = np.arange(12,dtype=float)
        w = np.column_stack((x,x[::-1],np.roll(x,4)))
        _,_,_,_,counts,_ = c.phase_counts(w)
        # Explicitly enumerate all 12^3 absolute assignments and average graph density.
        norm = w-w.mean(0)
        norm /= np.sqrt((norm**2).sum(0))
        samples = np.stack([np.roll(norm,k,axis=0) for k in range(12)])
        total = 0
        for i,j,k in np.ndindex(12,12,12):
            shifted = (samples[i,:,0],samples[j,:,1],samples[k,:,2])
            total += sum(float(np.sum(a*b))>=.7 for a,b in combinations(shifted,2))
        self.assertEqual(Fraction(total,3*12**3),Fraction(sum(counts),3*12))

    def test_partial_constant_and_nearly_constant_stations(self):
        x = np.arange(12,dtype=float)
        win = np.column_stack([x,x,x,-x,0*x,1e-7*x])
        win[:2,2] = np.nan
        row,_ = c.count(win,(4,6,3,.5))
        self.assertEqual((row["n_complete"],row["pairs"],row["edges_shift_00"]),(3,3,1))
        win[2,2] = np.nan
        row,_ = c.count(win,(3,3,1,1/3))
        self.assertEqual((row["n_complete"],row["pairs"]),(3,3))

    def test_masked_denominator_and_pair_direction(self):
        win = np.random.default_rng(333).normal(size=(12,6))
        j = c.phase_counts(win)[4]
        reverse = c.phase_counts(win[:,::-1])[4]
        self.assertEqual(j, [reverse[-k%12] for k in range(12)])
        self.assertEqual(sum(j),sum(reverse))
        with self.assertRaises(ValueError):
            c.phase_counts(win[:11])
        with self.assertRaises(ValueError):
            c.phase_counts(np.ones_like(win))


@unittest.skipUnless(DELIVERED,"read-only check with --delivered")
class ReplayTest(unittest.TestCase):
    def test_rational_endpoint_and_pair_arithmetic(self):
        by_group = {}
        for row in r.read(r.OUT/"raw_counts.csv"):
            key = (int(row["event_id"]),row["group"])
            group = by_group.setdefault(key,{})
            n = int(row["n_complete"])
            pairs = n*(n-1)//2
            self.assertEqual(pairs,int(row["pairs"]))
            e = sum(Fraction(int(row[f"edges_shift_{k:02}"]),pairs) for k in range(12))/12
            d = Fraction(int(row["edges_shift_00"]),pairs)
            old = Fraction(int(row["edges10"]),int(row["pairs10"]))
            group[int(row["lag_h"])] = (d,e,d-e,old)
        self.assertEqual(len(by_group),147)
        changes = {}
        for row in r.read(r.OUT/"event_values.csv"):
            key = (int(row["event_id"]),row["group"])
            group = by_group[key]
            for m,k in enumerate(("D0","E","D0_minus_E","D10")):
                f = sum(group[t][m] for t in range(-24,-14))/10
                n = sum(group[t][m] for t in (-3,-2,-1))/3
                for name,val in [("far",f),("near",n),("change",n-f)]:
                    self.assertAlmostEqual(float(row[k+"_"+name]),float(val),14)
                changes[key,k] = n-f
        for row in r.read(r.OUT/"paired_changes.csv"):
            eid = int(row["event_id"])
            for key in ("D0","E","D0_minus_E","D10"):
                for ctrl in ("quiet","at_risk"):
                    diff = changes[(eid,"event"),key]-changes[(eid,ctrl),key]
                    self.assertAlmostEqual(float(row["event_minus_"+ctrl+"_"+key]),float(diff),14)

    def test_bootstrap_independent_draw_layout_and_sorted_percentiles(self):
        rows = r.read(r.OUT/"paired_changes.csv")
        self.assertEqual(len(rows),49)
        indices = np.random.default_rng(20261223).choice(49,size=(10000,49),replace=True)
        for record in r.read(r.OUT/"summary.csv"):
            field = record["effect"]+"_"+record["metric"]
            vals = np.array([float(a[field]) for a in rows])
            self.assertAlmostEqual(float(record["change"]),vals.mean(),14)
            samples = np.sort(vals[indices].mean(axis=1))
            for key,q in [("ci95_low",.025),("ci95_high",.975)]:
                index = 9999*q
                j = floor(index)
                ref = samples[j]+(samples[j+1]-samples[j])*(index-j)
                self.assertAlmostEqual(float(record[key]),ref,14)


if __name__ == "__main__":
    unittest.main()
