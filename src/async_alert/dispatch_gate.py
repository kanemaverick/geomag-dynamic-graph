import numpy as np

_POLICIES = ("raw", "veto", "protect", "agree")

def _check(old, proposed, age, risk, policy):
    old = np.asarray(old)
    proposed = np.asarray(proposed)
    if old.ndim != 1 or proposed.ndim != 1:
        raise ValueError("inputs must be 1-D")
    if old.shape != proposed.shape:
        raise ValueError("length mismatch")
    if old.dtype != np.bool_ or proposed.dtype != np.bool_:
        raise ValueError("inputs must be bool")
    age = np.broadcast_to(np.asarray(age), old.shape)
    risk = np.broadcast_to(np.asarray(risk, float), old.shape)
    if age.dtype.kind not in 'iu' or not ((age >= 0) & (age <= 3)).all():
        raise ValueError("age must be an integer in 0..3")
    if policy not in _POLICIES:
        raise ValueError("unknown policy")
    if not (np.isfinite(risk) & (risk >= 0) & (risk <= 1)).all():
        raise ValueError("risk must be in [0,1]")
    return old, proposed, age, risk


def decide(old, proposed, age, risk, policy):
    old, proposed, age, risk = _check(old, proposed, age, risk, policy)
    if policy == "raw":
        return proposed.copy()
    if policy == "agree":
        return old & proposed
    if policy == "veto":
        return proposed & ~((age > 0) & (risk >= 0.5))
    add = (age == 0) | (risk < 0.20)
    return old | (proposed & add)

def self_check():
    o = np.array([True, False, True, False])
    p = np.array([False, True, False, True])
    # raw and agree
    assert np.array_equal(decide(o, p, 0, 0.0, "raw"), p)
    assert np.array_equal(decide(o, p, 2, 0.7, "agree"), o & p)
    # veto threshold and zero age
    assert not decide(p, p, 1, 0.5, "veto").any()
    assert np.array_equal(decide(p, p, 0, 0.5, "veto"), p)
    assert np.array_equal(decide(p, p, 2, 0.49, "veto"), p)
    # protect threshold and zero age
    assert np.array_equal(decide(o, p, 1, 0.20, "protect"), o)
    assert np.array_equal(decide(o, p, 1, 0.19, "protect"), o | p)
    assert np.array_equal(decide(o, p, 0, 0.99, "protect"), o | p)
    # reject bad risk
    for bad in (-0.01, 1.01, np.nan, np.inf):
        try:
            decide(o, p, 0, bad, "raw")
            raise AssertionError("bad risk accepted")
        except ValueError:
            pass
    # reject bad shape
    for a, b in ((o, p[:3]), (o, p[None, :])):
        try:
            decide(a, b, 0, 0.5, "raw")
            raise AssertionError("bad shape accepted")
        except ValueError:
            pass
    return True
