"""Audit published counts without observation files or trained models."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pytest

from signals import gate, station, split, quiet
from freeze import NAMES, context, decision, evaluate, within
from cursor import audit

TABLES = Path(__file__).parent/'tables'


def read(name):
    return pd.read_csv(TABLES/(name+'.csv'))


def test_gate_boundaries():
    d = np.zeros(12)
    z = -np.ones(12)
    z[7] = 0.
    z[9] = np.nan
    d[7] = -10
    d[8] = -9.99
    np.testing.assert_array_equal(gate(d, z, np.arange(6, 10)), [False, False, True, False])
    before = gate(d, z, np.array([8]))
    z[9:] = d[9:] = 9999.
    np.testing.assert_array_equal(before, gate(d, z, np.array([8])))


def test_station_missing_and_independence():
    rng = np.random.default_rng(42)
    lat = np.linspace(-75, 75, 68)
    x = rng.normal(size=(4, 24, 68))
    x[1] = np.nan
    x[2, -1, :25] = np.nan
    z = station(x, lat)
    assert np.isfinite(z).all() and (z[1] == 0).all()
    np.testing.assert_allclose(z[2:3], station(x[2:3, -3:], lat))
    high = np.abs(x[2, -3:, :][:, abs(lat) >= 55])
    assert z[2, 4] == pytest.approx(np.nanquantile(high, .75))


def test_calendar_margins():
    time = np.arange('2019-01-01', '2021-01-01', dtype='datetime64[h]')
    d = np.zeros(len(time))
    d[8760+2] = -51.
    ix = np.flatnonzero(quiet(d)[59:-3])+59
    data = dict(time=time, dst=d, ix=ix, x=ix[:, None], g=ix > 0)
    y = split(data, 2020, 2021)
    assert not len(y['events'])
    assert y['ix'][0] == 59 and y['ix'][-1] == 8784-4
    np.testing.assert_array_equal(y['x'][:, 0], y['ix']+8760)


def test_refractory_and_chain():
    assert audit([36], [31, 33, 35], 'merge24') == ({36: 33}, [])
    assert audit([36], [31, 33, 35], 'cool3') == ({36: 35}, [31])
    assert audit([36, 61], [34, 58], 'merge24') == ({36: 34}, [])
    assert audit([36, 61], [34, 59], 'merge24') == ({36: 34, 61: 59}, [])


def test_window_at_actual_trigger():
    a = dict(events=np.array([40]), ix=np.array([37, 38, 39]), g=np.array([0, 1, 0], bool))
    a['dst'] = np.zeros(60)
    a['dst'][40] = -51
    res = evaluate(a, np.ones(3, bool), 'merge24', context(a), verify=True)[0]
    assert res['early'] == res['opportunities'] == 1 and res['g_early'] == 0
    assert context(a, 1)[1] == set()
    s = pd.Series(dict(fallback=False, threshold=.6))
    risk = dict(base=np.array([.9, .7, .2]), joint=np.array([0., .1, 1.]))
    assert decision(a, risk, 'joint', .5, s).tolist() == [True, False, False]


def test_frozen():
    raw = (TABLES/'frozen.csv').read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(raw).hexdigest() == '140c3bce2cd735c9587ba2cd6d8ccb1aa390c066ed56ff388e1547ef9193bfe5'
    v = read('frozen')
    assert len(v) == 80 and (v.raw <= 104).all()
    for _, part in v.groupby(['year', 'rule']):
        assert set(part.model) == set(NAMES)
        base = part[part.model == 'base'].iloc[0]
        assert base.false <= {'merge24': 5, 'cool3': 10}[base.rule]
        for _, row in part.iterrows():
            assert within(row, base)


def test_pairing_and_false_alarms():
    ev, fa, tab = map(read, ['events', 'false', 'summary'])
    keys = ['period', 'case', 'rule']
    assert len(tab) == 110 and not tab.duplicated(keys+['model']).any()
    assert not ev.duplicated(keys+['event']).any()
    assert not fa.duplicated(keys+['first_bin']).any()
    assert (ev.opportunity == (ev.g_lead1 | ev.g_lead2)).all()
    e_groups = dict(list(ev.groupby(keys)))
    f_groups = dict(list(fa.groupby(keys)))
    for k, part in tab.groupby(keys):
        e, f = e_groups[k], f_groups[k]
        base = part[part.model == 'base'].iloc[0]
        for _, r in part.iterrows():
            lead = e[r.model]
            g = ((lead == 1) & (e.g_lead1 == 1)) | ((lead == 2) & (e.g_lead2 == 1))
            assert (e[r.model+'_g'] == g).all()
            assert (len(e), e.opportunity.sum(), g.sum(), (lead >= 1).sum(),
                    (lead >= 0).sum(), (lead == 2).sum(), (lead < 0).sum()) == (
                        r.n, r.opportunities, r.g_early, r.early, r.hits, r.two, r.missed)
            assert (g & (e.base_g == 0)).sum() == r.gains
            assert (~g & (e.base_g == 1)).sum() == r.losses
            assert (f[r.model] * f.in_gate).sum() == r.g_false
            assert f[r.model].sum() == r.false == r.g_false+r.other_false
            assert (f[r.model]-f.base == 1).sum() == r.new_false
            assert (f[r.model]-f.base == -1).sum() == r.gone_false
            assert r.raw_bad-base.raw_bad == r.new_bad-r.gone_bad
            assert r.passes == (within(r, base) and r.gains > r.losses)


def test_baseline_and_explanation():
    previous = pd.read_csv(TABLES.parents[1]/'station_gain/tables/summary.csv')
    old = previous[previous.model == 'lr_base']
    t = read('summary')
    current = t[(t.model == 'base') & t.period.isin(['main', 'extra'])]
    def select(data):
        return data.set_index(['period', 'case', 'rule']).sort_index()[
            ['raw', 'early', 'two', 'hits', 'missed', 'false']]
    pd.testing.assert_frame_equal(select(old[old.case == 'normal']), select(current[current.case == 'normal']))
    changes = read('changes')
    np.testing.assert_allclose(changes.background_margin + changes.low + changes.polar +
                               changes.jump_dispersion, changes.margin, atol=3e-6)
    assert ((changes.margin > 0) == changes.added).all()
