"""Separate retrospective development task. No label information feeds alerts."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline

import follow_audit
from policies import YEARS, annual, detect, StandardScaler, LogisticRegression
from warning_eval import save


def catalog(work, year):
    records = []
    data = (work/f'sc{year}.txt').read_bytes()
    source = Path(__file__).parent/'tables'/'sources.csv'
    expected = pd.read_csv(source).set_index('year').loc[year, 'sha256']
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Check SC catalog revision for {year} before reproducing')
    for line in data.decode('latin1').splitlines():
        p = line.split()
        if p[:1] == [str(year)]:
            assert p[-1] in ('SSC', 'SI', 'SI-')
            if p[-1] != 'SI-':
                h = np.datetime64(f'{year}-{int(p[1]):02}-{int(p[2]):02}T{int(p[3]):02}')
                records.append((h+np.timedelta64(round(float(p[4])*60), 's'), p[-1]))
    return records


def match(records, time):
    near = [(abs(t-time), t, kind) for t, kind in records
            if abs(int((t.astype('datetime64[h]')-time)/np.timedelta64(1, 'h'))) <= 1]
    return min(near)[2] if near else 'unmatched'


def recovery(field, j):
    block = field[j:j+4]
    common = block[:, np.isfinite(block).all(0)]
    if common.shape[1] < 10:
        return 'missing'
    if np.median(common.sum(0)) <= np.median(common[0])*.5:
        return 'recovered'
    return 'unconfirmed'


def outcomes(a, jumps):
    complete = [j for j in jumps if j+24 < len(a['time'])]
    offsets = {j: min([e-j for e in a['events'] if j < e <= j+24], default=0)
               for j in complete}
    assert list(offsets.values()) == follow_audit.audit(a['dst'], complete)
    return offsets


def condition(e):
    if not np.isfinite(e).all():
        return 'missing'
    return 'strong' if (e >= 3).all() else 'other'


def build(a, year, records, cases, sensitivity):
    for level in [5, 10, 15]:
        jumps = detect(a['ix'], a['field'], level)
        times = outcomes(a, jumps)
        h = np.array(list(times.values()))
        sensitivity.append(dict(year=year, minimum=level, complete=len(h),
                                censored=len(jumps)-len(h), no=int((h == 0).sum()),
                                h3=int(((h > 0) & (h <= 3)).sum()),
                                h6=int(((h > 0) & (h <= 6)).sum()), h24=int((h > 0).sum())))
        if level != 10:
            continue
        for j, amp in jumps.items():
            i = np.searchsorted(a['ix'], j)
            assert a['ix'][i] == j
            dt = a['time'][j].astype('datetime64[h]')
            offset = times.get(j, -1)
            rec = recovery(a['field'], j) if offset == 0 else 'excluded'
            z = dict(year=year, jump=str(dt), offset=offset, recovery=rec,
                     sc=match(records, dt), quiet=bool(a['quiet'][i]), large=bool(amp >= 20),
                     drive=condition(a['electric'][i:i+1]), sustained='excluded')
            # Keep predictors private. Only the earlier hourly state is used at j.
            for k in (0, 1):
                if offset < 0 or (k and offset == 1):
                    break
                assert a['ix'][i+k] == j+k
                if k:
                    z['sustained'] = condition(a['electric'][i:i+2])
                x = a['x'][i+k]
                z[f'x{k}'] = np.r_[amp, x[0], x[6], x[35:43]]
            cases.append(z)


def score(train, test, column, size):
    y = (train.offset > 0).to_numpy()
    if not len(test):
        return np.array([])
    if np.unique(y).size < 2:
        return np.full(len(test), (y.sum()+1)/(len(y)+2))
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
    lr.fit(np.stack(train[column])[:, :size], y)
    return lr.predict_proba(np.stack(test[column])[:, :size])[:, 1]


def risks(df):
    result = []
    for year in YEARS:
        for clock, feature in [('initial', 'x0'), ('paired_initial', 'x0'), ('update', 'x1')]:
            sample = df[df.offset >= 0]
            if clock != 'initial':
                sample = sample[sample.offset != 1]
            train, test = sample[sample.year < year], sample[sample.year == year]
            rows = test[['year', 'jump', 'offset', 'recovery']].copy()
            rows['clock'] = clock
            rows['train_n'] = len(train)
            for name, n in [('amplitude', 1), ('wind', 7), ('regional', 11)]:
                rows[name] = score(train, test, feature, n)
            result.append(rows)
    return pd.concat(result, ignore_index=True)


def scopes(table):
    yield '2015-24', table[table.year < 2025]
    for year, part in table.groupby('year'):
        yield str(year), part


def metrics(pred):
    for scope, rows in scopes(pred):
        for clock, part in rows.groupby('clock'):
            for target in ['all', 'vs_recovered']:
                sub = part if target == 'all' else part[(part.offset > 0) | (part.recovery == 'recovered')]
                y = sub.offset > 0
                for m in ['amplitude', 'wind', 'regional']:
                    p = sub[m]
                    both = y.nunique() == 2
                    yield dict(scope=scope, clock=clock, target=target, model=m, n=len(y),
                               positive=y.sum(), ap=average_precision_score(y, p) if both else None,
                               auc=roc_auc_score(y, p) if both else None,
                               brier=brier_score_loss(y, p) if len(y) else None)


def rates(df):
    for scope, table in scopes(df[df.offset >= 0]):
        for group in ['all', 'quiet', 'large', 'drive', 'sustained', 'sc']:
            for key, sub in ([('all', table)] if group == 'all' else table.groupby(group)):
                if key == 'excluded':
                    continue
                h = sub.offset
                yield dict(scope=scope, group=group, level=key, n=len(h),
                           h1_3=h.between(1, 3).sum(), h4_6=h.between(4, 6).sum(),
                           h7_24=h.between(7, 24).sum(), positive=(h > 0).sum(),
                           no=(h == 0).sum(), recovered=(sub.recovery == 'recovered').sum(),
                           missing=(sub.recovery == 'missing').sum())


def run(work, out):
    cases, sensitivity = [], []
    for filename, years in [('data', range(2012, 2025)), ('extra', [2025])]:
        with np.load(work/f'{filename}.npz') as raw:
            data = dict(raw)
        for year in years:
            records = catalog(work, year) if year in YEARS else []
            build(annual(data, year), year, records, cases, sensitivity)
    df = pd.DataFrame(cases)
    pred = risks(df)
    public = df[df.year >= 2015].drop(columns=['x0', 'x1'])
    save(public, out/'jumps.csv')
    save([x for x in sensitivity if x['year'] in YEARS], out/'sensitivity.csv')
    save(pred, out/'risk_scores.csv')
    save(list(metrics(pred)), out/'risk_metrics.csv')
    save(list(rates(public)), out/'rates.csv')
    (out/'sources.csv').write_bytes((work/'sources.csv').read_bytes())


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
