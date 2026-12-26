"""All inputs in this test file are generated in memory."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from numpy.testing import assert_array_equal as equal, assert_allclose as close

from conditional_alert import features as f
from conditional_alert import station_audit as audit
from conditional_alert.tests.synthetic_example import example, inputs

HERE = Path(__file__).resolve().parent


def fixture(n=640):
    raw = inputs(n)
    block = f.build_year(2012, *raw, f.fit_wind([raw[1]]))
    p = f.fit_transformer([block], fit_through=2012)
    keys = {k: block[k] for k in ("t", "issue_utc")}
    online = dict(**keys, W=block["x_raw"][:, f.W_IDX], W_std=f.transform(block, p)[:, f.W_IDX],
                  L_std=np.zeros((len(block["t"]), 3)))
    eligibility = dict(**keys, eligible=block["eligible"], complete=block["complete"])
    stations = dict(time=np.datetime64("2012", "h")+np.arange(n), mlat=raw[3], delta=raw[2],
                    valid=np.isfinite(raw[2]), main=raw[4], subset=raw[4] & (abs(raw[3]) < 60))
    diagnostics = dict(**keys, bz_finite=block["bz_valid"], bz_missing3=block["bz_missing3"])
    return (online, eligibility, stations, diagnostics), block, p


class Features(unittest.TestCase):
    def test_contract_example(self):
        block, p, views = example()
        close(block["response"][0], [0., .11552928931500243, 4.5, .5, 5.25, 1.25, 1.25,
                                    4., 3., 1., 2., 3.5, 0., 0.])
        self.assertEqual(len(set(f.NAMES)), 49)
        self.assertEqual([len(x) for x in f.VIEWS.values()], [29, 35, 49])
        layout = json.loads((HERE.parent/"slot_contract.json").read_text("utf-8-sig"))
        self.assertEqual(f.LAYOUT, layout["layout"])
        for idx, key in [(f.W_IDX, "W"), (f.M_IDX, "M_extra"), (f.S_IDX, "S_extra"), (f.HAZARD_IDX, "hazard")]:
            equal(idx, layout[key])
        x = f.assemble(*[np.array([part]) for part in (f.W_IDX, f.M_IDX, f.S_IDX)])
        equal(x, np.arange(49)[None, :])
        self.assertEqual(json.loads((HERE.parent/"feature_names.json").read_text())["names"], list(f.NAMES))

    def test_partition_adapter_and_bad_keys(self):
        data, base, p = fixture()
        b = f.from_partition(2012, *data)
        equal(b["x_raw"], base["x_raw"])
        equal(f.transform_partition(b, p), f.transform(base, p))
        self.assertTrue(audit.validate_coverage(b, data[2]["mlat"]))
        sub = f.from_partition(2012, *data, network="subset")
        self.assertFalse(sub["station_valid"][:, -2:].any())
        equal(sub["band_n"], [2, 2, 0])
        for i, key, ix in [(0, "issue_utc", 0), (1, "complete", -1), (2, "valid", (0, 0)),
                           (3, "bz_missing3", 0), (2, "time", 1)]:
            parts = list(data)
            parts[i] = copy.deepcopy(parts[i])
            arr = parts[i][key]
            arr[ix] = not arr[ix] if arr.dtype == bool else arr[ix]+1
            with self.assertRaises(ValueError, msg=key):
                f.from_partition(2012, *parts)
        b["W_std"][0, 0] += .001
        with self.assertRaisesRegex(ValueError, "mismatch"):
            f.transform_partition(b, p)

    def test_asof_prefix(self):
        raw = inputs(700)
        fill = f.fit_wind([raw[1]])
        for options in ({}, dict(lag=1), dict(seed=29), dict(shift_days=21)):
            a = f.build_year(2013, *raw, fill, **options)
            dst, wind, delta, lat, sel = copy.deepcopy(raw)
            t = 573
            dst[t-1:] = -100.
            for x in wind.values():
                x[t:] = np.nan
            delta[t:] = np.nan
            b = f.build_year(2013, dst, wind, delta, lat, sel, fill, **options)
            for k in ("x_raw", "eligible", "D", "bz_missing3", "response_valid",
                      "coverage", "source_valid", "abs_dst1", "dst_drop_lt10"):
                equal(a[k][:t-60], b[k][:t-60], err_msg=k)
            self.assertFalse(b["eligible"][t-60])
            self.assertTrue(a["eligible"][t-60])

    def test_raw_bz_and_bad_dst(self):
        raw = inputs()
        raw[1]["bz"][58:61] = [-10., np.inf, -8.]
        raw[1]["speed"][:] = np.nan
        fill, fallback = f.fit_wind([raw[1]], return_fallback=True)
        self.assertEqual(fill["speed"], 400)
        self.assertTrue(fallback["speed"])
        b = f.build_year(2012, *raw, fill)
        equal(b["bz_missing3"][:3], [True, True, False])
        self.assertFalse(b["bz_not_south3"][0])
        close(b["x_raw"][0, [9, 14, 19, 35]], [-8., 3.2, 400., 2.8])
        raw[0][47] = np.nan
        with self.assertRaisesRegex(ValueError, "Dst"):
            f.build_year(2012, *raw, fill)

    def test_empty_and_zero(self):
        raw = inputs()
        fill = f.fit_wind([raw[1]])
        raw[4][:] = False
        b = f.build_year(2012, *raw, fill)
        equal(b["empty_band"], [True]*3)
        self.assertTrue(np.isnan(b["response"]).all())
        self.assertFalse(b["coverage"].any())
        p = f.fit_transformer([b])
        equal(f.transform(b, p), f.transform(b, p, "W"))
        r = f.station_response(np.zeros((1, 3, 6)), raw[3])
        equal(r, np.zeros_like(r))
        single = f.station_response(np.zeros((1, 3, 1)), [0.])[0]
        self.assertTrue(np.isnan(single[[1, 3, 4, 6, 7, 11]]).all())
        self.assertEqual(single[0], 0.)

    def test_annual_boundary_and_lag(self):
        data, base, p = fixture()
        delay = f.from_partition(2012, *data, lag=1)
        for k in ("coverage", "response", "response_valid", "station_h"):
            equal(delay[k][1:], base[k][:-1])
        equal(delay["x_raw"][:, f.W_IDX], base["x_raw"][:, f.W_IDX])
        equal(delay["eligible"], base["eligible"])
        self.assertTrue(audit.validate_coverage(delay, data[2]["mlat"]))
        delay["coverage"][0, 0] += .01
        with self.assertRaisesRegex(ValueError, "t=61"):
            audit.validate_coverage(delay, data[2]["mlat"])
        with self.assertRaises(ValueError):
            f.fit_transformer([delay])
        data[2]["delta"][0] = 1.
        with self.assertRaisesRegex(ValueError, "cross-year"):
            f.station_features(2012, base["t"], data[2]["delta"], data[2]["mlat"], data[2]["main"])

    def test_shift_per_station_not_per_row(self):
        data, base, _ = fixture()
        for days in f.SHIFT_DAYS:
            k = 24 * days
            d = copy.deepcopy(data)
            s = d[2]
            s["delta"][58:61, 0] = 999.
            s["delta"][58+k:61+k, 0] = np.nan
            s["delta"][60, 2] = np.nan
            s["valid"] = np.isfinite(s["delta"])
            real = f.from_partition(2012, *d)
            lagged = f.from_partition(2012, *d, shift_days=days)
            self.assertTrue(np.isnan(lagged["response"][:k-60]).all())
            donor = np.where(s["valid"][58+k:61+k], s["delta"][58:61], np.nan)
            equal(lagged["response"][k], f.station_response(donor[None], s["mlat"])[0])
            for key in ("response_valid", "coverage", "station_valid", "eligible", "t"):
                equal(real[key], lagged[key])
            p = f.fit_transformer([lagged])
            self.assertTrue(np.isfinite(f.transform_partition(lagged, p)).all())

    def test_noise_and_prefix(self):
        data, b, p = fixture()
        before = None
        for seed in f.NOISE_SEEDS:
            noise = f.from_partition(2012, *data, seed=seed)
            equal(noise["source_valid"], b["response_valid"])
            equal(noise["coverage"], b["coverage"])
            a, *_ = fixture(100)
            equal(f.from_partition(2012, *a, seed=seed)["response"], noise["response"][:37])
            self.assertFalse(np.array_equal(before, noise["response"], equal_nan=True) if before is not None else False)
            before = noise["response"]
            equal(noise["response"], f.from_partition(2012, *data, seed=seed)["response"])
            pn = f.fit_transformer([noise])
            nx = f.transform_partition(noise, pn)
            ix = f.W_IDX + f.M_IDX
            equal(nx[:, ix], f.transform(b, p)[:, ix])
            with self.assertRaises(ValueError):
                f.transform_partition(noise, p)
        for bad in (dict(shift_days=3), dict(seed=1), dict(shift_days=7, seed=42)):
            with self.assertRaises(ValueError):
                f.from_partition(2012, *data, **bad)

    def test_scale_and_fit_boundary(self):
        _, block, _ = fixture()
        x = block["x_raw"]
        x[:, 25] = np.nan
        x[:, 26] = 3.
        x[:, 27] = np.nan
        x[:3, 27] = [3., 1., 5.]
        x[-2:, 27] = 1e5
        p = f.fit_transformer([block], fit_through=2012)
        equal(p["locked"][[25, 26, 27]], [True, True, False])
        self.assertEqual(p["fill"][27], 3.)
        x[:, 25:27] = 4.
        z = f.transform(block, p)
        self.assertFalse(z[:, 25:27].any())
        self.assertEqual(z[-1, 27], 8.)
        with self.assertRaises(ValueError):
            f.fit_transformer([block, dict(block, year=2013)], fit_through=2012)
        self.assertEqual(audit.expected_split(2012, 2013), "forward")
        self.assertEqual(audit.expected_split(2013, 2014), "val")
        self.assertEqual(audit.expected_split(2013, 2015), "eval")
        for c, y in ((2012, 2014), (2014, 2017), (2020, 2022), (2019, 2025)):
            with self.assertRaises(ValueError):
                audit.expected_split(c, y)


class QC(unittest.TestCase):
    def test_no_ref_and_qc_boundaries(self):
        a = np.zeros((8, 5, 3))
        a[:, :, 0] = [30000., 30000., 18000., 75000., np.nan]
        ref = audit.reference_oracle([a])
        equal(ref[:4, 3], [30000., 30000., 18000., 75000.])
        self.assertTrue(np.isnan(ref[4]).all())
        b = a.copy()
        b[:, 4, 0] = 35000.
        b[1, :2, 0] += [2000., 3500.]
        b[2, :2, 0] += [2001., 3501.]
        b[4, 2:4, 0] += [-1., 1.]
        b[6, 0, 1] = 2100.
        b[6, 1, 2] = np.nan
        delta = audit.diff_oracle(b, ref, [59.99, -60., 0., 90., 30.])
        self.assertTrue(np.isnan(delta[0]).all() and np.isnan(delta[:, 4]).all())
        equal(delta[1, :2], [2000., 3500.])
        self.assertTrue(np.isnan(delta[2:4, :2]).all())
        self.assertTrue(np.isnan(delta[4:6, 2:4]).all())
        self.assertTrue(np.isnan(delta[6:, :2]).all())
        self.assertTrue(np.isfinite(audit.reference_oracle([a, b])[4]).all())
        self.assertTrue(np.isnan(audit.reference_oracle([a])[4]).all())

    def test_network_cutoff(self):
        utc = np.arange("2012", "2013", dtype="datetime64[h]")
        v = np.ones((len(utc), 5), bool)
        v[0] = False
        v[101:, 0] = False
        v[100:, 1] = False
        split = int(np.ceil((len(utc)-1)*.75))
        v[split+1:, 2] = False
        v[split:, 3] = False
        a = audit.reconstruct_network([2012], 2012, [v], [utc], np.ones(5, bool))
        equal(a["main"], [1, 0, 1, 1, 1])
        equal(a["subset"], [0, 0, 1, 0, 1])
        self.assertEqual(a["possible"], 8783)
        calendar = [np.arange(str(y), str(y+1), dtype="datetime64[h]") for y in range(2012, 2017)]
        vs = [(np.arange(len(t)) != 0)[:, None] for t in calendar]
        mo = calendar[-1].astype("datetime64[M]").astype(int) % 12
        for months in (5, 6):
            vs[-1][:, 0] = (mo < months) & (np.arange(len(mo)) != 0)
            q = audit.reconstruct_network(range(2012, 2017), 2016, vs, calendar, [True])
            self.assertEqual(q["active_months"][0], months)
            self.assertEqual(q["subset"][0], months == 6)

    def test_no_mid_fold_activation(self):
        a = {}
        for year in (2012, 2013):
            utc = np.arange(str(year), str(year+1), dtype="datetime64[h]")
            v = np.zeros((len(utc), 3), bool)
            v[1:, 0] = True
            a[year] = dict(time=utc, valid=v, delta=np.where(v, 1., np.nan),
                           main=np.array([True, False, False]), subset=np.array([True, False, False]),
                           mlat=np.array([20., 45., 80.]), codes=np.array(["ABG", "CKI", "MOS"]))
        ref = [True, False, False]
        audit.check_frozen_stations(a, 2012, ref)
        a[2013]["main"][2] = True
        with self.assertRaisesRegex(ValueError, "changed main"):
            audit.check_frozen_stations(a, 2012, ref)


if __name__ == "__main__":
    unittest.main()
