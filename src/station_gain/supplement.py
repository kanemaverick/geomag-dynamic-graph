"""Post-hoc control. Keep the primary scores and validation file untouched."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from models import design, segment
from verify import lock


def run(qc, extra, work):
    out = work/'supplement'
    out.mkdir(exist_ok=True)
    stats, coverage = [], []
    a = segment(qc, 2012, 2022)
    x = design(a)[0]
    scale = StandardScaler().fit(x)
    def signal(z):
        f = scale.transform(z)
        f[:, 25:33] = 0.
        return f
    labels = np.isin(a['ix'][:, None]+[1, 2, 3], a['events'])
    w = 1 + labels @ np.array([5., 11., 11.])
    model = LogisticRegression(solver='liblinear', C=.1, random_state=42, max_iter=1000)
    model.fit(signal(x), labels.any(1), sample_weight=w/w.mean())

    def describe(data, which, sel):
        z = np.isfinite(data['delta'][data['ix'][sel]]).sum(1)
        coverage.append(dict(period=which, hours=len(z), mean=z.mean(), minimum=z.min(),
                             maximum=z.max(), high=(z >= .8*68).sum()))
    describe(a, 'train', slice(None))
    for name, path, start, end in [('val', qc, 2022, 2023), ('main', qc, 2023, 2025),
                                   ('extra', extra, 2025, 2026)]:
        a = segment(path, start, end)
        for lag in ([0] if name == 'val' else [0, 1]):
            fname = 'val.npz' if name == 'val' else f'{name}{lag}.npz'
            with np.load(work/fname) as z:
                scores = dict(z)
            data = design(a, lag)[0]
            scores['lr_signal'] = model.predict_proba(signal(data))[:, 1]
            if name == 'val':
                thresholds = lock(a, {'lr_signal': scores['lr_signal']})
                thresholds.to_csv(out/'signal.csv', index=False, lineterminator='\n')
                thresholds = pd.concat([pd.read_csv(work/'thresholds.csv',
                                                     float_precision='round_trip'), thresholds])
                print('additional thresholds frozen', flush=True)
            np.savez(out/fname, **scores)
            if lag:
                continue
            y = np.isin(a['ix'][:, None]+[2, 3], a['events']).any(1)
            parts = {name: np.ones(len(y), bool)}
            if name == 'main':
                for year in (2023, 2024):
                    parts[str(year)] = a['time'][a['ix']].astype('datetime64[Y]') == np.datetime64(str(year))
            for part, sel in parts.items():
                describe(a, part, sel)
                for k, s in scores.items():
                    if k[-1].isdigit():
                        continue
                    sub = thresholds[thresholds.model == k]
                    counts = {r.rule: (s[sel] >= r.threshold).sum() for r in sub.itertuples()}
                    stats.append(dict(period=part, model=k, hours=sel.sum(), positives=y[sel].sum(),
                                      ap=average_precision_score(y[sel], s[sel]), **counts))
    for fname, rows in [('ranking', stats), ('coverage', coverage)]:
        pd.DataFrame(rows).to_csv(out/(fname+'.csv'), index=False, lineterminator='\n',
                                  float_format='%.6f')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
