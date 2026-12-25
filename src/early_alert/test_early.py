"""Run pytest here without raw observations. The committed paired tables are rechecked."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from check import check
from inputs import CANDIDATES, features, observed, quiet
from compare import compare
import ring_score

TABLES = Path(__file__).resolve().parent/'tables'


def test_frozen_validation_and_test_grid():
    import hashlib
    import json

    path = TABLES / 'validation.csv'
    content = path.read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(content).hexdigest() == (
        '9eaeb05515ac704299ed742ae2b12bbfe781b80eb289b55a872540c4c078333b'
    )
    val = pd.read_csv(path, float_precision='round_trip')
    assert (val.false <= val.budget).all()
    assert (val.false3 <= 2 * val.budget).all()
    assert (val.raw <= 4 * (val.events + val.budget)).all()
    ranked = val[val.budget == 5].sort_values(
        ['early', 'hits', 'false', 'false3', 'raw'],
        ascending=[False, False, True, True, True],
    )
    plan = json.loads((TABLES / 'selection.json').read_text(encoding='utf-8'))
    assert ranked.iloc[0].to_dict() == plan
    learned = ranked[ranked.model.isin([m.__name__ for m in CANDIDATES])]
    winner = learned.iloc[0].model
    test = pd.read_csv(TABLES / 'test.csv')
    keys = ['period', 'rule', 'model', 'budget']
    grid = pd.MultiIndex.from_product(
        [['2023-24', '2025'], ['merge24', 'cool3'], val.model.unique(), [2, 3, 5, 7, 12]],
        names=keys,
    )
    assert test.set_index(keys).index.sort_values().equals(grid.sort_values())
    assert (test.primary == ((test.budget == 5) & (test.model == plan['model']))).all()
    assert (test.best_fit == ((test.budget == 5) & (test.model == winner))).all()
    assert (test.hits + test.missed == test.events).all()
    np.testing.assert_allclose(test.early_rate, test.early / test.events, atol=1e-8)
    np.testing.assert_allclose(test.false_fraction, test.false / (test.hits + test.false), atol=1e-8)


def test_summary_from_event_ledger():
    refs, comparisons = compare(TABLES)
    for name, result in [('reference', refs), ('paired', comparisons)]:
        pd.testing.assert_frame_equal(pd.read_csv(TABLES/(name+'.csv')), result,
                                      check_dtype=False, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize('lead', [1, 2, 3])
def test_hour_start_definition(lead):
    d = np.zeros(60)
    d[36] = -50
    assert check(d, [36-lead], [True], 0, len(d)) == (1, 1, 0, int(lead >= 2), int(lead == 3))


def test_quiet_and_merge_edges():
    d = np.zeros(95)
    d[[30, 55, 75]] = -51
    assert not quiet(d)[53] and quiet(d)[54]
    assert check(d, [28, 52], [1, 1], 0, 95) == (2, 1, 0, 1, 0)
    assert check(d, [28, 53], [1, 1], 0, 95) == (2, 2, 0, 2, 0)
    assert check(d, [26, 28, 29], [1, 1, 1], 0, 95, True) == (2, 1, 1, 0, 0)
    d[22] = np.nan
    assert check(d, [28], [1], 0, 95) == (1, 0, 1, 0, 0)
    with pytest.raises(ValueError):
        check(d, [28], [], 0, 95)


@pytest.mark.parametrize('model', [*CANDIDATES, ring_score])
def test_future_changes_do_not_affect_features(model):
    rng = np.random.default_rng(42)
    a = dict(mlat=np.linspace(-80, 80, 68), B=rng.normal(size=(90, 68, 3)))
    for k in ('dst', 'speed', 'bz', 'pressure', 'density'):
        a[k] = rng.random(90)
    ix = np.array([59, 63])
    expected = features(model, observed(a), ix)
    for k in a:
        if k != 'mlat':
            a[k][64:] += 1e5
    np.testing.assert_array_equal(features(model, observed(a), ix), expected)


def test_delay_shifts_the_matching_window():
    from timing import timing
    d = np.zeros(60)
    d[36] = -50
    assert timing(d, [34], [True], 0, 60, 0, False) == (1, 1, 0, 1, 0)
    assert timing(d, [34], [True], 0, 60, 1, False) == (1, 1, 0, 0, 0)
    assert timing(d, [35], [True], 0, 60, 1, False) == (1, 0, 1, 0, 0)
    assert timing(d, [32], [True], 0, 60, 1, False) == (1, 1, 0, 1, 1)


def test_delay_control_matches_primary_rows():
    df = pd.read_csv(TABLES/'delay.csv')
    test = pd.read_csv(TABLES/'test.csv')
    keys = ['period', 'rule', 'model']
    cols = ['events', 'hits', 'early', 'two', 'false']
    control = df[df.delay_h == 0].set_index(keys)[cols].sort_index()
    expected = test[test.budget == 5].set_index(keys)[cols].sort_index()
    pd.testing.assert_frame_equal(control, expected)
