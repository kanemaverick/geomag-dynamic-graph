r"""Reproducible unit & integration tests for the SOPHIE–WDC substorm network pipeline.

Run with:
  pytest tests/test_pipeline.py
or:
  python -m unittest tests/test_pipeline.py
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import compute_igrf13_dipole_coords, classify_dipole_band


def _load_mod(filename: str, modname: str):
    spec = importlib.util.spec_from_file_location(modname, SRC_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


net_mod = _load_mod("03_network_analysis.py", "net_mod_test")


class TestSubstormNetworkPipeline(unittest.TestCase):
    def test_igrf13_dipole_coords(self) -> None:
        # North geomagnetic pole under IGRF-13 (2020) is near (80.65N, -72.68E)
        mlat_pole, _ = compute_igrf13_dipole_coords(80.65, -72.68)
        self.assertGreater(mlat_pole, 89.5)
        # Ottawa (45.403N, -75.552E) is sub-auroral (~54.8N dipole)
        mlat_ott, _ = compute_igrf13_dipole_coords(45.403, -75.552)
        self.assertTrue(53.0 <= mlat_ott <= 56.5)
        self.assertEqual(classify_dipole_band(mlat_ott), "Sub-auroral (50-60N)")
        # Memambetsu (43.91N, 144.19E) is mid-lat (~36N dipole)
        mlat_mmb, _ = compute_igrf13_dipole_coords(43.91, 144.19)
        self.assertTrue(34.0 <= mlat_mmb <= 38.5)
        self.assertEqual(classify_dipole_band(mlat_mmb), "Mid-lat (<50N)")

    def test_pairwise_corr_matches_scipy_with_nans_and_large_offset(self) -> None:
        rng = np.random.default_rng(12345)
        # 30 minutes x 12 stations with large 20,000 nT baseline offset (like raw H)
        base = rng.normal(0.0, 10.0, size=(30, 12)) + 20000.0
        # Inject shared signal into first 4 stations
        common = rng.normal(0.0, 25.0, size=(30, 1))
        base[:, :4] += common
        # Inject NaNs keeping >=25 valid minutes per station (and make station 11 fail with 10 NaNs)
        base[0:2, 0] = np.nan
        base[5:8, 1] = np.nan
        base[10:12, 2] = np.nan
        base[0:10, 11] = np.nan  # only 20 valid -> inactive

        r_mat, vp, n_act, n_vp = net_mod.compute_pairwise_corr_window(
            base, min_valid=25, min_stations=10, min_pairs=45
        )
        self.assertEqual(n_act, 11)
        self.assertEqual(n_vp, 55)  # C(11, 2) = 55; pair (0,1) has 25 common valid minutes

        for i in range(11):
            for j in range(i + 1, 11):
                ok = np.isfinite(base[:, i]) & np.isfinite(base[:, j])
                self.assertTrue(vp[i, j])
                r_ref, _ = pearsonr(base[ok, i], base[ok, j])
                self.assertAlmostEqual(float(r_mat[i, j]), float(r_ref), places=10)

    def test_strict_causality_no_future_leakage(self) -> None:
        rng = np.random.default_rng(99)
        H1 = np.cumsum(rng.normal(0.0, 2.0, size=(200, 12)), axis=0) + 18000.0
        H2 = H1.copy()
        # Massively perturb strictly future samples t > 100
        H2[101:, :] += 50000.0

        dH1 = np.full_like(H1, np.nan)
        dH1[1:] = H1[1:] - H1[:-1]
        dH2 = np.full_like(H2, np.nan)
        dH2[1:] = H2[1:] - H2[:-1]

        lags = np.array([-15, -5, 0])
        res1 = net_mod.evaluate_epoch_series(dH1, np.array([100]), lags, [0.7], {}, centered=False)
        res2 = net_mod.evaluate_epoch_series(dH2, np.array([100]), lags, [0.7], {}, centered=False)
        np.testing.assert_array_equal(res1["thr_0.7"], res2["thr_0.7"])

    def test_cluster_bootstrap_deterministic_and_unbiased(self) -> None:
        rng = np.random.default_rng(7)
        # 50 clusters, 2 obs per cluster, true shift +0.05
        cl = np.repeat([f"2022-01-{d:02d}" for d in range(1, 51)], 2)
        vals = rng.normal(0.05, 0.02, size=len(cl))
        s1 = net_mod.cluster_bootstrap_mean(vals, cl, n_reps=1000, seed=42)
        s2 = net_mod.cluster_bootstrap_mean(vals, cl, n_reps=1000, seed=42)
        self.assertEqual(s1, s2)
        self.assertEqual(s1["n_events"], 100)
        self.assertEqual(s1["n_clusters"], 50)
        self.assertGreater(s1["ci95_lo"], 0.0)
        self.assertLess(s1["p_two_sided"], 0.01)


if __name__ == "__main__":
    unittest.main()
