"""Descriptive cross-checks. Never change a decision after replay."""
from pathlib import Path
import sys
import pandas as pd
from align_data import HERE, save
from year_review import review, self_check

KEYS = ['case','rule','reference','model']
COLS = ['early','hits','false','raw_bad','g_false','other_false']


def annual(w, paired):
    old = paired.set_index(KEYS)
    for (case, rule), block in w[w.year < 2025].groupby(['case','rule']):
        for ref in ('asof','wait'):
            base = block[block.model == ref].set_index('year')[COLS]
            for name, g in block.groupby('model'):
                diff = g.set_index('year')[COLS]-base
                r = review(diff.reset_index().to_dict('records'))
                check = old.loc[(case,rule,ref,name), :]
                assert r['passed'] == check.passed and r['gain_years'] == check.gaining
                assert r['loss_years'] == check.losing
                yield dict(case=case, rule=rule, reference=ref, model=name, **r)


def restore(events, changes, w):
    source = HERE.parent/'jump_escalation'/'tables'/'events.csv'
    live = pd.read_csv(source).query("model == 'previous'")
    for (case, year, rule), g in events.groupby(['case','year','rule']):
        on = live[(live.year == year) & (live.rule == rule)]
        base = g[g.model == 'asof']
        assert set(on.crossing) == set(base.crossing)
        ideal = set(on[on.lead_h > 0].crossing)
        before = set(base[base.lead_h > 0].crossing)
        for name in ('wait','ridge','guard','direct43','veto'):
            diff = g[g.model == name]
            assert not diff.crossing.duplicated().any()
            after = (before-set(diff.crossing)) | set(diff[diff.lead_h > 0].crossing)
            r = w.loc[(case,year,rule,name)]
            assert len(after) == r.early and len(after-before) == r.gained
            assert len(before-after) == r.lost
            key = (case,year,rule,name)
            added, gone = changes.get(key, (0,0))
            assert added == r.new_false and gone == r.gone_false
            yield dict(case=case, year=year, rule=rule, model=name, live=len(ideal),
                       asof=len(before), early=len(after), missing=len(ideal-before),
                       restored=len((ideal-before) & after), extra=len(after-ideal-before),
                       lost=len(before-after))


def run(out):
    assert self_check()
    w = pd.read_csv(out/'warnings.csv')
    p = pd.read_csv(out/'paired.csv')
    save(list(annual(w,p)), out/'review.csv')
    key = ['case','year','rule','model']
    changes = {tag: (g.added.sum(), (~g.added).sum())
               for tag,g in pd.read_csv(out/'false_changes.csv').groupby(key)}
    save(list(restore(pd.read_csv(out/'events.csv'), changes, w.set_index(key))),
         out/'restored.csv')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
