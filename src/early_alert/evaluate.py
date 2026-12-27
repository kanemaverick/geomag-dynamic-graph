"""Train only on 2012-21. Select on 2022 and persist the choices before testing."""
import argparse
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from inputs import CANDIDATES, features, observed, period, quiet, read

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'model/code/exp_gnn_dst/scripts'))
from run_warning_audit import strict_1to1_frozen_24h_audit, at_risk_3h_cooldown_warning
from src.models import OBrienMcPherron2000Model

BUDGETS = (2, 3, 5, 7, 12)
PRIMARY = 5


def scores(a, issue, risk, models):
    # All estimators are local outputs of inputs.py. Never load untrusted pickles.
    idx = issue[risk]
    obs = observed(a)
    out = {}
    for module in CANDIDATES:
        name = module.__name__
        model = joblib.load(models/(name+'.joblib'))
        out[name] = model.predict_proba(features(module, obs, idx))[:, 1]
    out['mean4'] = np.mean(list(out.values()), axis=0)
    import ring_score
    out['ring_score'] = features(ring_score, obs, idx)[:, 0]
    # Extra control: same gate and validation search applied to the original physics model.
    pred, _ = OBrienMcPherron2000Model().predict_with_stats(
        *(a[k][idx] for k in ('dst', 'bz', 'speed', 'pressure')))
    out['obrien_tuned'] = -pred.min(axis=1)
    result = {}
    for name, vec in out.items():
        assert np.isfinite(vec).all()
        s = np.full(len(issue), -np.inf)
        s[risk] = vec
        result[name] = s
    return result


def summarize(trigger, events, cooldown=False):
    """Fast calibration counter. Test results are computed with the original audit as well."""
    episodes = []
    for t in trigger:
        if cooldown:
            if not episodes or t - episodes[-1][0] >= 3:
                episodes.append([t])
        elif not episodes or t - episodes[-1][-1] > 24:
            episodes.append([t])
        else:
            episodes[-1].append(t)
    leads = []
    used = set()
    for ep in episodes:
        for t in ep:
            e = next((t+h for h in (1, 2, 3) if t+h in events and t+h not in used), None)
            if e is not None:
                used.add(e)
                leads.append(e-t)
                break
    return len(events), len(leads), len(episodes)-len(leads), len(leads)-leads.count(1), leads.count(3)


def choice_key(row):
    return (row['early'], row['hits'], -row['false'], -row['false3'], -row['raw'])


def freeze(a, models, tables):
    lo, hi, issue, risk = period(a, 2022, 2023)
    # Discard all post-validation hours before generating any features.
    a = {k: v if k == 'mlat' else v[lo:hi] for k, v in a.items()}
    dst = a['dst']
    issue = issue-lo
    events = set(np.flatnonzero((dst <= -50) & np.r_[False, quiet(dst)[:-1]]))
    from check import check
    rows = []
    for name, s in scores(a, issue, risk, models).items():
        candidates = []
        # At most 4 raw trigger hours per event + budget; avoid exploiting chain merging.
        grid = np.unique(s[risk])[::-1][:4*(len(events)+max(BUDGETS))]
        for threshold in np.r_[np.nextafter(grid[0], np.inf), grid]:
            raw = issue[s >= threshold]
            n, hits, fa, early, two = summarize(raw, events)
            _, _, fa3, _, _ = summarize(raw, events, True)
            candidates.append(dict(model=name, threshold=float(threshold), events=n,
                                   raw=len(raw), hits=hits, early=early, two=two, false=fa, false3=fa3))
        for b in BUDGETS:
            feasible = [r for r in candidates if r['false'] <= b and r['false3'] <= 2*b
                        and r['raw'] <= 4*(len(events)+b)]
            best = max(feasible, key=choice_key)
            mask = s >= best['threshold']
            for cool in [False, True]:
                assert check(dst, issue, mask, 0, len(dst), cool) == summarize(issue[mask], events, cool)
            rows.append(dict(budget=b, **best))
    primary = max([r for r in rows if r['budget'] == PRIMARY], key=choice_key)
    print('Locked on 2022', primary)
    for r in rows:
        r['primary'] = int(r == primary)
    pd.DataFrame(rows).to_csv(tables/'validation.csv', index=False)
    (tables/'selection.json').write_text(json.dumps(primary, indent=2)+'\n', encoding='utf-8')
    (tables/'training.json').write_bytes((models/'training.json').read_bytes())

def test(a, models, tables, external):
    from check import check
    val = pd.read_csv(tables/'validation.csv', float_precision='round_trip')
    plan = json.loads((tables/'selection.json').read_text(encoding='utf-8'))
    assert val.primary.sum() == 1 and val.loc[val.primary == 1].iloc[0].to_dict() == plan
    learned = {m.__name__ for m in CANDIDATES}
    champion = max([r for r in val.to_dict('records') if r['model'] in learned
                    and r['budget'] == PRIMARY], key=choice_key)['model']
    periods = [(2023, 2025, a)]
    if external:
        periods.append((2025, 2026, read(external, 2025, 2026)))
    results, ledger = [], []
    for start, stop, data in periods:
        label = '2023-24' if start == 2023 else '2025'
        lo, hi, issue, risk = period(data, start, stop)
        t, d = data['time'], data['dst']
        sc = scores(data, issue, risk, models)
        print(label, 'rows/at risk', len(issue), risk.sum(), flush=True)
        for row in val.to_dict('records'):
            name, b = row['model'], row['budget']
            mask = sc[name] >= row['threshold']
            assert not (mask & ~risk).any()
            # Trigger adapter only. These values encode booleans, never Dst forecasts.
            flag = np.broadcast_to(np.where(mask, -51., 0.)[:, None], (len(issue), 3))
            options = dict(period_start=str(t[lo]), period_end=str(t[hi-1]))
            for rule, fn in [('merge24', strict_1to1_frozen_24h_audit),
                             ('cool3', at_risk_3h_cooldown_warning)]:
                s, log = fn(t, d, issue, flag, -50., **options)
                counts = (s['n_events'], s['hits'], s['false_alarms'],
                          s['lead_2h']+s['lead_3h'], s['lead_3h'])
                separate = check(d, issue, mask, lo, hi, cooldown=(rule == 'cool3'))
                assert counts == separate, (name, b, rule, counts, separate)
                n, hits, fa, early, two = counts
                result = dict(period=label, rule=rule, model=name, budget=b,
                              primary=row['primary'], best_fit=int(b == PRIMARY and name == champion),
                              events=n, raw=int(mask.sum()), hits=hits, missed=n-hits,
                              early=early, two=two, false=fa, early_rate=early/n,
                              false_fraction=fa/(hits+fa) if hits+fa else None)
                results.append(result)
                if b == PRIMARY and rule == 'merge24':
                    print(name, 'events/hits/false/early/two', counts, flush=True)
                    for rec in log:
                        is_hit = rec['record_type'] == 'ALERT_HIT'
                        ledger.append(dict(period=label, model=name, record=rec['record_type'],
                                           first_trigger_bin=rec['alert_start_utc'],
                                           matched_bin=rec['trigger_match_utc'],
                                           onset_bin=rec['event_time_utc'],
                                           net_hours=int(rec['lead_h'])-1 if is_hit else ''))
    pd.DataFrame(results).to_csv(tables/'test.csv', index=False, float_format='%.8f')
    pd.DataFrame(ledger).to_csv(tables/'episodes.csv', index=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['freeze', 'test'])
    parser.add_argument('original', type=Path)
    parser.add_argument('models', type=Path)
    parser.add_argument('tables', type=Path)
    parser.add_argument('--external', type=Path)
    args = parser.parse_args()
    args.tables.mkdir(exist_ok=True, parents=True)
    a = read(args.original, 2012, 2025)
    if args.stage == 'freeze':
        freeze(a, args.models, args.tables)
    else:
        test(a, args.models, args.tables, args.external)


if __name__ == '__main__':
    main()
