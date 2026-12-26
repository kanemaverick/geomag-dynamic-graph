import numpy as np
import pytest

import conditional


def test_stale_and_outside_are_negative():
    t = np.array([4, 0, 3, 1, 2, 0, 1])
    hit, ahead = conditional.tasks(t)
    np.testing.assert_array_equal(hit, [False, False, True, True, True, False, True])
    np.testing.assert_array_equal(ahead, [True, False, True, False])


def test_window_is_shared_and_limits_product():
    p = np.array([0., .9, .8, 1.])
    q = np.array([1., .1, .9, 0.])
    scores = conditional.combine(p, q)
    np.testing.assert_array_equal(scores['window'], p)
    np.testing.assert_allclose(scores['product'], [0., .09, .72, 0.])
    assert np.all(scores['product'] <= p)
    assert scores['window'].argmax() != scores['product'].argmax()


def test_reject_bad_conditional():
    with pytest.raises(AssertionError):
        conditional.combine(np.zeros(2), np.array([np.nan, 0.]))
    with pytest.raises(AssertionError):
        conditional.combine(np.zeros(2), np.ones(1))


def test_held_out_truth_does_not_filter_predictions():
    rng = np.random.default_rng(42)

    def block(year):
        x = rng.normal(size=(50, 88)).astype('float32')
        return dict(year=year, issue=np.arange(50), events=np.array([10, 40]),
                    y=np.tile([2, 1, 0, -1, -1], 10), views={'real_state': x})

    history, val, test = map(block, (2013, 2014, 2015))
    history['y'][:] = -1
    for t in history['events']:
        history['y'][t-2:t+1] = [2, 1, 0]
    scores = conditional.fit([history], val, test, 'state')
    for b in (val, test):
        b['events'] = np.array([], dtype=int)
        b['y'][:] = -1
        b['issue'] += 10
    other = conditional.fit([history], val, test, 'state')
    for key, x in scores.items():
        assert x.shape == (100,) and np.all((0 <= x) & (x <= 1))
        np.testing.assert_array_equal(x, other[key])


def test_conditional_archive():
    from pathlib import Path
    import pandas as pd
    from review import interactions
    root = Path(__file__).parent / 'tables' / 'conditional'
    p = pd.read_csv(root/'paired.csv')
    g = pd.read_csv(root/'interactions.csv')
    draws = np.random.default_rng(42).integers(0, 10, (5000, 10))
    actual = interactions(p, draws, ('product', 'window'), ('base', 'mask', 'raw', 'perm'), target='state')
    pd.testing.assert_frame_equal(g, actual)
    for row in g.itertuples():
        w = p[p.rule == row.rule].pivot(index='year', columns='model', values=row.metric)
        delta = (w.product_state-w['product_'+row.reference])-(w.window_state-w['window_'+row.reference])
        assert row.total == delta.sum()
        assert (row.min_leave, row.max_leave) == ((delta.sum()-delta).min(), (delta.sum()-delta).max())
