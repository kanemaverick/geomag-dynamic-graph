"""Post-replay explanation of changed decisions. Catalog times are not model inputs."""
import sys
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from signals import pack, segment, predict
from freeze import decision


def sudden_times(folder):
    manifest = Path(__file__).resolve().parents[1]/'station_gain/tables/sources.csv'
    hashes = pd.read_csv(manifest).set_index('cache').sha256
    hours = []
    for key in ('ssc2023', 'ssc2024'):
        raw = (folder/key).read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[key]:
            raise ValueError(f'Check catalog version for {key} before linking SSC')
        for line in raw.decode('latin-1').splitlines():
            if line.startswith('20') and line.strip().endswith('SSC'):
                y, m, d, h, minute = line.split()[:5]
                hours.append(np.datetime64(f'{y}-{m}-{d}T{h}:{minute}'))
    return hours


def explain(qc, work, catalogs, dest):
    ssc = sudden_times(catalogs)
    a = pack(segment(qc, 2023, 2025))
    fitted = joblib.load(work/'model2023.joblib')
    scores = predict(a, fitted)
    v = pd.read_csv(work/'frozen.csv', float_precision='round_trip')
    b = v[(v.year == 2023) & (v.rule == 'cool3')].set_index('model')
    cut = b.loc['base', 'threshold']
    mask = decision(a, scores, 'joint', cut, b.loc['joint'])
    ref = scores['base'] >= cut
    model = fitted[1]['joint']
    terms = fitted[0].transform(a['x'])*model.coef_
    rows = []
    for j in np.flatnonzero(mask != ref):
        t = a['ix'][j]
        report = a['time'][t]+np.timedelta64(1, 'h')
        prev = [s for s in ssc if report-np.timedelta64(24, 'h') <= s <= report]
        e = next((e for e in a['events'] if 1 <= e-t <= 3), None)
        v = terms[j]
        background = model.intercept_[0]+v[:25].sum()
        margin = background+v[25:].sum()-logit(b.loc['joint', 'threshold'])
        assert np.isclose(expit(background+v[25:].sum()), scores['joint'][j])
        rows.append(dict(issue=str(report), event=str(a['time'][e]) if e else '',
                         prior_ssc=str(max(prev)) if prev else '',
                         added=int(mask[j]), base=scores['base'][j], joint=scores['joint'][j],
                         background_margin=background-logit(b.loc['joint', 'threshold']),
                         low=v[25:29].sum(), polar=v[29:33].sum(),
                         jump_dispersion=v[33:].sum(), margin=margin))
    pd.DataFrame(rows).to_csv(dest/'changes.csv', index=False, lineterminator='\n',
                              float_format='%.6f')


if __name__ == '__main__':
    explain(*map(Path, sys.argv[1:]))
