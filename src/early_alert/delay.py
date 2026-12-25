"""Post-hoc uniform end-to-end delay; no retraining, new gating or threshold selection."""
from pathlib import Path
import sys
import pandas as pd
from evaluate import read, scores, period, PRIMARY
from timing import timing


def stress(models, tables, files):
    val = pd.read_csv(tables/'validation.csv', float_precision='round_trip')
    ref = pd.read_csv(tables/'test.csv')
    records = []
    for path, (first, start, stop, label) in zip(files, [(2012, 2023, 2025, '2023-24'),
                                                        (2025, 2025, 2026, '2025')]):
        a = read(path, first, stop)
        lo, hi, issue, risk = period(a, start, stop)
        sc = scores(a, issue, risk, models)
        for row in val[val.budget == PRIMARY].itertuples():
            mask = sc[row.model] >= row.threshold
            for rule in ['merge24', 'cool3']:
                sel = ref[(ref.period == label) & (ref.budget == PRIMARY)
                          & (ref.rule == rule) & (ref.model == row.model)]
                assert len(sel) == 1
                for lag in (0, 1):
                    values = timing(a['dst'], issue, mask, lo, hi, lag, rule == 'cool3')
                    fields = ('events', 'hits', 'false', 'early', 'two')
                    if lag == 0:
                        assert values == tuple(sel.iloc[0][f] for f in fields)
                    records.append(dict(period=label, model=row.model, rule=rule,
                                        delay_h=lag, **dict(zip(fields, values))))
    pd.DataFrame(records).to_csv(tables/'delay.csv', index=False)
    print('Checked all zero-delay rows against test.csv')


if __name__ == '__main__':
    stress(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
