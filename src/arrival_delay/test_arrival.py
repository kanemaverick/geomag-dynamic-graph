"""Offline synthetic checks and consistency of the public ledgers."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import shifted
import target_audit
from arrival_data import compensate
from dispatch_score import Calendar
from timeaudit import audit
from replay_arrival import pair
from post_check import decompose, sensitivity

ROOT = Path(__file__).parent/'tables'


def read(name):
    return pd.read_csv(ROOT/(name+'.csv'))


@pytest.mark.parametrize('d', [0, 1, 2])
def test_clock(d):
    for delay in range(1, 7):
        a = np.zeros(48)
        a[25+delay] = -50
        h = delay-1-d
        for mod in (shifted, target_audit):
            lead = mod.targets(a, [25], d)
            assert lead.item() == (h if 0 <= h <= 2 else -1)
            assert mod.weights(lead).item() == {0: 6, 1: 12, 2: 12}.get(h, 1)
            assert mod.targets(a, [25], d).shape == (1,)


def test_missing():
    a = np.zeros(48)
    a[27] = np.nan
    for mod in (shifted, target_audit):
        assert mod.targets(a, [24], 2).tolist() == [-2]
        assert mod.targets(np.zeros(48), [45], 2).tolist() == [-2]
        with pytest.raises(ValueError):
            mod.targets(a, [28], 1)
        with pytest.raises(ValueError):
            mod.targets(a, [45], 2)


def test_feature_cut():
    raw = dict(delta=np.ones((24, 2)), mlat=np.array([20, 72]))
    raw.update({k: np.arange(24, dtype=float) for k in ('bz', 'pressure', 'speed', 'dst')})
    t = np.array([14])
    before = compensate(raw, t, 1)
    raw['delta'][14:] = -1.e4
    for k in ('bz', 'pressure', 'speed', 'dst'):
        raw[k][15:] = -1.e4
    np.testing.assert_array_equal(before, compensate(raw, t, 1))
    assert not np.array_equal(before, compensate(raw, t, 0))
    raw['delta'][:] = np.nan
    assert np.isfinite(compensate(raw, t, 1)).all()


def test_stale_and_cooling():
    a = dict(ix=np.array([60, 61, 62, 63]), issue=np.arange(62, 66),
             gate=np.ones(4, bool), events=[64])
    c = Calendar(a, 1)
    for rule in ['cool3', 'merge24']:
        m, lead, fa = c.score(a['gate'], rule, True)
        assert lead == {64: 2} and m['raw_bad'] == m['stale'] == 1
        assert fa == ({65} if rule == 'cool3' else set())
    with pytest.raises(ValueError):
        audit([64], [60, 60], 1, 'merge24')


def test_validation():
    data = (ROOT/'locked.csv').read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(data).hexdigest() == '0ab839a2831107dfa54ef906dd1eb8754aeb84e0f1daffdde601484ac1753b25'
    f = read('locked')
    assert len(f) == 1210 and not f.duplicated(['year','case','rule','model']).any()
    assert (f.false <= f.budget).all() and (f.raw_bad <= f.empty_budget).all()
    assert (f.raw[~f.fallback] <= 104).all()
    assert (f.trial_early[~f.fallback] >= 0).all() and (f.trial_hits[~f.fallback] >= 0).all()
    assert read('labels').hours.sum() == 550913 and len(read('folds')) == 55


def test_replay():
    a = read('warnings')
    assert len(a) == 2288
    for value, expected in [(a.hits+a.missed, a.n), (a.g_false+a.other_false, a.false),
                            (a.false+a.hits, a.issued)]:
        assert (value == expected).all()
    assert (a.two <= a.early).all() and (a.early <= a.hits).all()
    assert (a.stale <= a.raw_bad).all() and not a.stale[a.d == 0].any()
    assert not read('boundary').iloc[:, 4:].to_numpy().any()
    k = ['case','year','rule']
    base = a[a.model == 'previous'].set_index(k)
    for field, difference in [('early', a.gained-a.lost), ('false', a.new_false-a.gone_false)]:
        assert (a[field].to_numpy()-base[field].reindex(a.set_index(k).index).to_numpy()
                == difference.to_numpy()).all()


def test_path():
    a = read('warnings')
    b = read('same_age')
    assert not b.excluded.any()
    key = ['case','year','rule','model']
    cols = ['early','hits','false','raw_bad','stale']
    pd.testing.assert_frame_equal(a.set_index(key).loc[b.set_index(key).index, cols],
                                  b.set_index(key)[cols])
    for name, rows in [('recovery', decompose(ROOT)), ('sensitivity', sensitivity(a)),
                       ('paired', pair(a))]:
        pd.testing.assert_frame_equal(pd.DataFrame(rows), read(name))
