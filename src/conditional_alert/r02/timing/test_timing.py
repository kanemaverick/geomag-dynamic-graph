"""Pure synthetic regression tests for the paired timing model."""
import unittest

import numpy as np

from . import ARMS, SCENARIOS, FitFailure, fit, from_observations, score, training_block
from .core import design, objective, quality


def synthetic(seed=8, length=336):
    rng = np.random.default_rng(seed)
    t = np.arange(61, length-2)
    lat = np.array([-72., -37., -12., 10., 25., 42., 58., 72., 89.])
    selected = np.array([True]*8 + [False])
    delta = rng.normal(size=(length,len(lat)))
    delta[0] = np.nan
    delta[:, ~selected] = np.nan
    delta[80:83] = np.nan
    delta[180:184, :4] = np.nan
    delta[200:214, 5:] = np.nan
    visible = rng.normal(size=(len(t), 7))
    config = dict(center=np.linspace(.1,.2,10), std=np.linspace(.3,1.3,10),
                  locked=np.zeros(10,bool), selected=selected.copy())
    config["locked"][8] = True
    args = dict(year=2000, visible=visible, delta=delta, mlat=lat,
                selected=selected, scaling=config)
    return args, t, t % 17 != 0, np.isin(t % 37, [5,6])


class TestTiming(unittest.TestCase):
    def setUp(self):
        self.args, self.t, self.ok, self.early = synthetic()
        self.views = from_observations(**self.args)
        self.block = training_block(self.views,self.ok,self.early)

    def test_calendar_before_sampling(self):
        on, late = self.views["on"], self.views["late1"]
        self.assertEqual(late["h"][0],59)
        np.testing.assert_array_equal(late["h"], self.t-2)
        for key in ("m","s","noise","q","valid"):
            np.testing.assert_array_equal(late[key][1:], on[key][:-1])
        np.testing.assert_array_equal(on["w"], late["w"])
        np.testing.assert_array_equal(self.block["rows"], np.flatnonzero(self.ok[:-2]))
        np.testing.assert_array_equal(self.block["y"], self.early[self.block["rows"]])

    def test_latest_difference_is_invisible_to_delayed_view(self):
        self.args["delta"][83:,self.args["selected"]] = 4.
        new = from_observations(**self.args)
        for arm in ARMS:
            for name, end in (("on",83), ("late1",84)):
                np.testing.assert_array_equal(design(new[name],arm,self.t<=end),
                                              design(self.views[name],arm,self.t<=end))
        self.assertFalse(np.array_equal(new["on"]["s"][self.t==84],
                                        self.views["on"]["s"][self.t==84]))

    def test_no_fallback_across_clocks(self):
        on, late = self.views["on"], self.views["late1"]
        self.assertTrue(on["s"][self.t==84].any())
        self.assertFalse(late["s"][self.t==84].any())
        self.assertFalse(late["noise"][~late["valid"]].any())
        self.assertFalse(on["valid"][:,2].any())
        gap = self.views["out3"]
        np.testing.assert_array_equal(gap["w"], on["w"])
        sc = self.args["scaling"]
        np.testing.assert_array_equal(gap["m"][0], -sc["center"][:6]/sc["std"][:6])
        for arm in ARMS:
            self.assertFalse(design(gap,arm)[:,-4:].any())

    def test_confidence_uses_three_observation_hours(self):
        coverage = np.array([[1.,.75,0.,0.,.75,-.25]])
        q = quality(coverage,np.array([4,0,4]))
        self.assertAlmostEqual(q[0], (.5+(.75+1.+1.)/3.)/2.)
        on = self.views["on"]
        np.testing.assert_array_equal(design(on,"S_robust")[:,-4:],on["s"]*on["q"])
        np.testing.assert_array_equal(design(on,"N_pair")[:,-4:],on["noise"]*on["q"])
        self.assertFalse(design(on,"M")[:,-4:].any())

    def test_fixed_denominator(self):
        twins = dict(on=self.views["on"],late1=self.views["on"])
        block = training_block(twins,self.ok,self.early)
        np.testing.assert_allclose(fit([block],"S_now")["beta"],fit([block],"S_pair")["beta"],
                                   atol=1e-10,rtol=0.)
        for arm in ARMS:
            fitted = fit([self.block],arm)
            self.assertEqual(fitted["n"],len(self.block["rows"]))
            self.assertLessEqual(fitted["max_abs_gradient"],1e-6)
            for name in SCENARIOS:
                p = score(self.views[name],fitted)
                self.assertEqual(p.shape,self.t.shape)
                self.assertTrue(((p>=0.) & (p<=1.)).all())

    def test_gradient_and_curvature(self):
        x = np.linspace(-.2,.3,18)
        dx = np.linspace(.3,-.6,18)*1e-5
        loss = lambda z: objective(z,[self.block],"S_robust")
        _,g,h = loss(x)
        plus, gp, _ = loss(x+dx)
        minus, gm, _ = loss(x-dx)
        self.assertLess(abs((plus-minus)/2 - g@dx),1e-9)
        np.testing.assert_allclose((gp-gm)/2,h@dx,atol=1e-9,rtol=0.)

    def test_selection_and_failure(self):
        self.args["scaling"]["selected"][0] = False
        with self.assertRaises(ValueError):
            from_observations(**self.args)
        with self.assertRaises(FitFailure):
            fit([training_block(self.views,self.ok,np.zeros_like(self.ok))],"S_now")
        with self.assertRaises(ValueError):
            training_block(self.views,self.ok[1:],self.early)

    def test_empty_network(self):
        self.args["selected"][:] = False
        self.args["scaling"]["selected"][:] = False
        self.args["delta"][:] = np.nan
        for view in from_observations(**self.args).values():
            self.assertFalse(view["q"].any())
            self.assertFalse(view["s"].any())
            self.assertFalse(view["noise"].any())


if __name__ == "__main__":
    unittest.main()
