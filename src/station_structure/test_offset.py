import numpy as np
import torch
from offset import Correction, shift, past, fit


def test_bound_and_zero():
    model = Correction()
    assert not model(torch.randn(16, 63)).any()
    with torch.no_grad():
        model.out.weight.fill_(1)
    assert not model(torch.zeros(16,63)).any()
    p = np.array([0., .1, .2, .5, .99, 1.])
    np.testing.assert_array_equal(shift(p, np.zeros_like(p)), p)
    delta = np.linspace(-1, 1, len(p))
    result = shift(p, delta)
    assert result[0] == 0 and result[-1] == 1
    logit = lambda x: np.log(x[1:-1]/(1-x[1:-1]))
    np.testing.assert_allclose(logit(result)-logit(p), delta[1:-1])


def test_oof_tail_excluded(tmp_path):
    for x in [.1, .9]:
        np.savez(tmp_path/'fold_2015_base.npz', gate=np.array([.2,.3,x,x]))
        np.testing.assert_array_equal(past(tmp_path,2014,2), [.2,.3])


def test_no_driver_or_eval_label_leak():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    def row(year):
        return dict(year=year, oof=rng.random(64).astype('float32'),
                    y=rng.integers(-1,3,64),
                    views={'space':rng.normal(size=(64,88)).astype('float32')})
    train, val, test = map(row, (2013,2014,2015))
    p = np.full(128, .15, dtype='float32')
    ref = fit([train],val,test,'space',p)
    assert np.isfinite(ref).all() and not np.array_equal(ref,p)
    for r in (val,test):
        r['oof'][:] = np.nan
        r['y'][:] = -1
    for r in (train,val,test):
        r['views']['space'][:, :25] = np.nan
    np.testing.assert_array_equal(ref, fit([train],val,test,'space',p))
