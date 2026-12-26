"""Cross-route synthetic contracts. No archive or learned artifact is needed."""
import unittest
from itertools import product

import numpy as np

from .cooldown.core import Clock, forward_sample
from .cooldown.replay import replay
from .joint_path import features as path
from .joint_path.core import early, probabilities, training_paths
from .local_rank import model as rank
from .local_rank.clocks import timeline
from .local_rank.pairing import year_block
from .year_robust import features as annual
from .year_robust.core import targets


class SharedInputs(unittest.TestCase):
    def test_calendar_noise_masks_and_views(self):
        rows = np.array([61, 63, 65, 66, 1040, 8700])
        x = np.arange(len(rows) * 49, dtype=float).reshape(-1, 49) / 100
        mask = np.ones((len(rows), 14), dtype=bool)
        mask[:2, :3] = False
        mask[:, 4] = False
        modules = (annual, path, rank)
        base = annual.pseudo_raw(2016, rows, mask)
        z = annual.transform_pseudo(base, annual.fit_pseudo(base[:4]))
        self.assertTrue(np.all(z[:, 4] == 0))
        for module in modules:
            u = module.pseudo_raw(2016, rows, mask)
            np.testing.assert_array_equal(u, base)
            u2 = module.pseudo_raw(2016, rows[2:], mask[2:])
            np.testing.assert_array_equal(u2, u[2:])
            zz = module.transform_pseudo(u, module.fit_pseudo(u[:4]))
            np.testing.assert_array_equal(zz, z)
        for tag in ("S", "W", "M", "N42"):
            pseudo = z if tag == "N42" else None
            expected = annual.view_x(x, tag, pseudo)
            np.testing.assert_array_equal(path.view_x(x, tag, pseudo), expected)
            np.testing.assert_array_equal(rank.design(x, "point" if tag == "S" else tag, pseudo), expected)
            self.assertEqual(expected.shape, x.shape)

    def test_first_passage_and_early_hour_labels(self):
        n = 190
        events = np.array([65, 94, 122, 161, 188])
        series = np.zeros(n)
        series[events] = -50
        t = np.arange(61, n - 2)
        eligible = np.array([np.all(series[k-25:k-1] > -50) for k in t])
        complete = t + 4 < n
        nearest = np.r_[events, n+99][np.searchsorted(events, t-1)]
        found = nearest <= t + 4
        z = series[t-1]
        grouped = year_block(2013, t, eligible, complete, events, np.where(found, nearest, -1),
                             np.where(found, nearest-t, 99), z)
        expected = targets(t, events) >= 0
        use = eligible & complete
        clock = Clock(2013, 2012, "forward", eligible, np.zeros((len(t), 5)))
        sample = forward_sample(clock, events)
        np.testing.assert_array_equal(sample.early, expected & use)
        np.testing.assert_array_equal(grouped["y"], expected[use])
        ids, delta = training_paths(t, eligible, complete, series[t-2], z, n)
        np.testing.assert_array_equal(t[ids], t[use & (t <= n-6)])
        crossed = series[t[ids]-2, None] + delta <= -50
        pattern = crossed @ (1 << np.arange(4))
        joint, separate, _ = probabilities(np.eye(16, dtype=np.int64)[pattern])
        for law in (joint, separate):
            np.testing.assert_array_equal(early(law), expected[ids])

    def test_matched_time_and_alarm_grouping(self):
        t = np.arange(61, 128)
        events = np.array([68, 96, 123])
        ok = np.ones(len(t), dtype=bool)
        clock = Clock(2015, 2013, "evaluation", ok, np.zeros((len(t), 5)))
        keys = np.array([64, 65, 66, 67, 68, 92, 94, 95])
        for vector in product((False, True), repeat=len(keys)):
            raw = keys[list(vector)].tolist()
            for rule in ("cool3", "merge24_same_raw"):
                a = replay(clock, events, raw, rule)
                b = timeline(t, ok, events, np.isin(t, raw), rule)
                self.assertEqual(a["matched"], b["matched"])
                self.assertEqual(a["false"], set(b["false_at"]))
                self.assertEqual(a["issued"], {alert["first"] for alert in b["alerts"]})
                self.assertTrue(all(a["stats"][k] == v for k, v in b["counts"].items()))
