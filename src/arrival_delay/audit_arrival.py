"""Cross-check all training, validation and evaluation labels."""
from pathlib import Path
import sys
import numpy as np
from arrival_data import frame, observed_leads, shifted, SCENARIOS, save
import target_audit


def verify(work, out):
    rows = []
    for case, (s, d) in SCENARIOS.items():
        for year in range(2012, 2026):
            df, a, x, j = frame(work, year, s, d)
            lead = observed_leads(a, d)
            alt = target_audit.targets(a['dst'], a['ix'], d)
            assert np.array_equal(lead, alt) and (lead >= -1).all()
            assert np.array_equal(shifted.weights(lead), target_audit.weights(alt))
            assert np.isfinite(x).all() and np.isfinite(j).all()
            assert np.array_equal(a['issue'], a['ix']+1+d)
            if s:
                _, other, xx, _ = frame(work, year, 0, d)
                assert np.array_equal(a['ix'], other['ix'])
                assert np.array_equal(x[:, :25], xx[:, :25])
            rows.append(dict(case=case, year=year, hours=len(lead), post=len(df),
                             zero=(lead == 0).sum(), one=(lead == 1).sum(), two=(lead == 2).sum()))
    save(rows, out/'labels.csv')
    print('Verified', sum(row['hours'] for row in rows), 'labels')


if __name__ == '__main__':
    verify(*map(Path, sys.argv[1:]))
