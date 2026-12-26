"""Compare against repository ledgers, without the hourly data or weights."""
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest

BASE = Path(__file__).resolve().parents[1]
REFERENCE = BASE/'extension/tables'
REF_NAMES = ['gnn_static_geo', 'gnn_dynamic_obs', 'gnn_identity', 'gnn_dynamic_perm',
             'nograph_station_gru', 'obrien_mcpherron_2000']


def compare(tables):
    summary = pd.read_csv(REFERENCE/'warning_summary.csv')
    ledger = pd.read_csv(REFERENCE/'warning_ledger.csv')
    test = pd.read_csv(tables/'test.csv')
    new = pd.read_csv(tables/'episodes.csv')
    val = pd.read_csv(tables/'validation.csv')
    assert ((val.false <= val.budget) & (val.false3 <= 2*val.budget)).all()
    assert len(test) == len(val) * 2 * test.period.nunique()
    refs, comparisons = [], []
    for case, period in [('full_2324', '2023-24'), ('year_2025', '2025')]:
        dataset = test[(test.period == period) & (test.budget == 5)]
        if dataset.empty:
            continue
        def subset(df, m, mode):
            return df[(df['case'] == case) & (df.model == m) & (df.seed_basis == 'ensemble')
                      & (df.threshold_nT == -50) & (df['mode'] == mode)]
        for base in REF_NAMES:
            for mode, rule in [('risk_3h', 'cool3'), ('pre_upto_3h', 'merge24')]:
                rows = subset(summary, base, mode)
                assert len(rows) == 1
                r = rows.iloc[0]
                refs.append(dict(period=period, rule=rule, model=base,
                                 events=r.n_eligible, raw=r.raw_trigger_hours,
                                 hits=r.hits, early=r.lead_2h+r.lead_3h, two=r.lead_3h,
                                 false=r.false_alarms))
            old = subset(ledger, base, 'pre_upto_3h')
            old = old[old.outcome.isin(['hit', 'miss'])].copy()
            # Extension dates denote bin ends; our onset_bin denotes its START.
            old['bin'] = (pd.to_datetime(old.event_end_utc, utc=True)
                          - pd.Timedelta(hours=1)).dt.strftime('%Y-%m-%dT%H')
            old_early = set(old.loc[old.lead_h >= 2, 'bin'])
            assert len(old_early) == refs[-1]['early']
            for row in dataset[dataset.rule == 'merge24'].itertuples():
                q = new[(new.period == period) & (new.model == row.model)]
                events = q.onset_bin.dropna()
                assert len(events) == row.events == len(set(events)) == len(old)
                assert set(events) == set(old.bin)
                early = set(q.loc[q.net_hours >= 1, 'onset_bin'])
                assert len(early) == row.early and (q.net_hours == 2).sum() == row.two
                assert (q.record == 'ALERT_FALSE_ALARM').sum() == row.false
                assert (q.record == 'ALERT_HIT').sum() == row.hits
                gains, losses = len(early-old_early), len(old_early-early)
                p = binomtest(gains, gains+losses).pvalue if gains+losses else 1.
                comparisons.append(dict(period=period, model=row.model, reference=base,
                                        events=row.events, shared=len(early & old_early),
                                        gains=gains, losses=losses,
                                        delta_early_pp=100*(gains-losses)/row.events,
                                        delta_false=row.false-refs[-1]['false'],
                                        paired_p_unadjusted=p))
    return pd.DataFrame(refs), pd.DataFrame(comparisons)


if __name__ == '__main__':
    import sys
    tables = Path(sys.argv[1])
    baselines, pairs = compare(tables)
    for name, result in [('reference', baselines), ('paired', pairs)]:
        result.to_csv(tables/(name+'.csv'), index=False, float_format='%.8f')
    print(len(baselines), 'reference rows and', len(pairs), 'paired contrasts verified')
