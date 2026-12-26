"""Tiny executable adapter example. No external files or actual observations."""
import numpy as np
from conditional_alert import features as f


def inputs(n=70):
    h = np.arange(n, dtype=float)
    dst = np.zeros(n)
    dst[63] = -50.
    wind = dict(bz=np.full(n, -6.), speed=400.+h, pressure=2.+h/100., density=np.full(n, 5.))
    wind["bz"][59] = np.nan
    lat = np.array([10., 30., 40., 55., 60., -75.])
    delta = (h[:, None] % 7 - 3.) * np.arange(1., 7.)[None, :]
    delta[0] = np.nan
    delta[60, [0, 4]] = np.nan
    return dst, wind, delta, lat, np.ones(6, bool)


def example():
    raw = inputs()
    fill = f.fit_wind([raw[1]])
    block = f.build_year(2012, *raw, fill)
    np.testing.assert_array_equal(block["t"], np.arange(61, 68))
    np.testing.assert_array_equal(block["eligible"], [1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(block["complete"], [1, 1, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(block["D"], [0, 0, 0, 0, -50, 0, 0])
    np.testing.assert_array_equal(block["bz_missing3"], [1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_equal(block["x_raw"][0, f.M_IDX], [.5, -.5, 1., 0., .5, -.5])
    np.testing.assert_equal(block["x_raw"][0, [0, 9, 19]], [0., -6., 460.])
    params = f.fit_transformer([block], fit_through=2012)
    assert params["n_fit"] == 4
    views = {name: f.transform(block, params, name) for name in ("W", "M", "S")}
    for name, x in views.items():
        assert x.shape == (7, 49) and (abs(x) <= 8).all()
        assert not x[:, sorted(set(range(49)).difference(f.VIEWS[name]))].any()
        np.testing.assert_equal(x[:, f.VIEWS[name]], views["S"][:, f.VIEWS[name]])
    return block, params, views


if __name__ == "__main__":
    b, p, views = example()
    print("synthetic 2012 prefix | t", b["t"].tolist(), "| eligible", b["eligible"].tolist())
    print("t=61 | 6 coverage", b["coverage"][0].tolist(), "| raw Bz missing3", b["bz_missing3"][0])
    print("t=61 | 14 responses", b["response"][0].tolist())
    print("fit", p["n_fit"], "| views", {k: v.shape for k, v in views.items()}, "| PASS")
