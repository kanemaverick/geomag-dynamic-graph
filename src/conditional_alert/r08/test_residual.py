"""Deterministic synthetic tests for the four-horizon correction."""
import unittest

import numpy as np

if __package__:
    from . import residual as rs
else:
    import residual as rs


def sample(n):
    rng = np.random.default_rng(8149)
    i = rng.random(n) > .3
    x = np.column_stack((i, rng.uniform(0., 8., n) * i))
    y = rng.normal(0., 3., size=(n, 4)) + x @ np.arange(-4., 4.).reshape(2, 4)
    return x, y


def independent_error():
    x, y = sample(8231)
    model = rs.fit_residual(x, y)
    aug = np.vstack((x, np.eye(2) * np.sqrt(10.)))
    fitted = np.column_stack([np.linalg.lstsq(aug, np.r_[v, 0., 0.], rcond=None)[0] for v in y.T])
    return float(np.abs(fitted - model["coef"]).max())


class ResidualTests(unittest.TestCase):
    def test_independent_augmented_least_squares(self):
        self.assertLess(independent_error(), 1.e-10)

    def test_exact_penalty_and_no_intercept(self):
        x = np.array([[1., 0.], [1., 0.], [0., 0.]])
        y = np.array([[12., 6., 24., -60.], [0., 0., 0., 0.], [123.]*4])
        model = rs.fit_residual(x, y)
        np.testing.assert_allclose(model["coef"][0], [1., .5, 2., -5.], atol=1.e-14)
        np.testing.assert_array_equal(model["coef"][1], np.zeros(4))
        np.testing.assert_array_equal(rs.predict(model, x, np.zeros_like(y))[2], np.zeros(4))

    def test_inactive_design_and_negative_zero(self):
        x, y = sample(90)
        x[:] = 0.
        y[::2, 0] = -0.
        m = rs.fit_residual(x, y)
        self.assertTrue(np.all(m["coef"] == 0.))
        self.assertEqual(rs.predict(m, x, y).tobytes(), y.tobytes())

    def test_response_separation_and_update_sign(self):
        x, y = sample(121)
        r = np.zeros_like(y)
        r[:, 2] = 100.*x[:, 1]
        m = rs.fit_residual(x, r)
        a = rs.predict(m, x, y)
        np.testing.assert_array_equal(a[:, [0, 1, 3]], y[:, [0, 1, 3]])
        self.assertGreater((a[:, 2]-y[:, 2]).max(), 500.)
        b = rs.predict(rs.fit_residual(x, -r), x, y)
        np.testing.assert_allclose(a+b, 2.*y, atol=1.e-12)

    def test_repeated_columns_and_zero_readiness(self):
        x, y = sample(300)
        x[:, 1] = x[:, 0]
        m = rs.fit_residual(x, y)
        np.testing.assert_allclose(m["coef"][0], m["coef"][1], atol=1.e-12)
        out = rs.predict(m, x, y)
        missing = x[:, 0] == 0.
        self.assertEqual(out[missing].tobytes(), y[missing].tobytes())
        self.assertLessEqual(m["relative_error"].max(), 1.e-10)

    def test_no_future_or_inplace_update(self):
        x, y = sample(4201)
        m = rs.fit_residual(x, y)
        a, b = x.copy(), y.copy()
        p = rs.predict(m, x, y)
        self.assertEqual(a.tobytes(), x.tobytes())
        self.assertEqual(b.tobytes(), y.tobytes())
        a[4100:] = 0.
        b[4100:] += 1.e3
        np.testing.assert_array_equal(rs.predict(m, a, b)[:4100], p[:4100])
        np.testing.assert_array_equal(m["coef"], rs.fit_residual(x, y)["coef"])

    def test_net_three_hours(self):
        a = np.array([[-10., -15., -13., -24.], [-42., -50., -51., -32.]])
        np.testing.assert_array_equal(rs.net3(a), [-14., 10.])
        a[:, 1:3] += 500.
        np.testing.assert_array_equal(rs.net3(a), [-14., 10.])

    def test_bad_inputs(self):
        x, y = sample(60)
        m = rs.fit_residual(x, y)
        for a,b in ((x[:0],y[:0]),(x[:2],y),(x,y[:, 1:]),(x[:, :1],y),(x,y*np.nan)):
            with self.assertRaises(ValueError):
                rs.fit_residual(a, b)
        for pair in ((0., 1.),(1., -1.),(1., 8.1),(.2, 0.),(1., np.inf)):
            a = x.copy()
            a[0] = pair
            with self.assertRaises(ValueError):
                rs.predict(m, a, y)
        with self.assertRaises(ValueError):
            rs.predict({"coef":np.zeros((3,4))}, x, y)


if __name__ == "__main__":
    unittest.main()
