"""Direct scalar check of the selected rule. Offline caches required."""
from pathlib import Path
import sys
import json
import pandas as pd
from search import clocks, MAIN, PREV
from reasons import audit


def verify(paths,out):
    expected = pd.read_csv(out/'warnings.csv').set_index(['case','rule','year','model'])
    assert json.loads((out/'frozen.json').read_text())['best']['params'] == [2,0,60,20,100,65,20,3]
    records = []
    for fold,inputs,refs in clocks(paths,range(2015,2026),('cool3','merge24')):
        f = fold.f
        raw = []
        last_source = False
        for stamp, a, _, p, b, q, r, m, h, ok in zip(f['issue'],*inputs):
            if not ok:
                last_source = False
                continue
            base = a and r < .65 and q >= .20
            extra = (p or b) and q >= .60 and r < .20 and m+h > -50 and (q >= .80 or last_source)
            if base or extra:
                raw.append(int(stamp))
            last_source = p or b
        lead, fa, empty, blocked = audit(f['events'].tolist(),raw,fold.rule)
        row = expected.loc[fold.case,fold.rule,fold.year,'proposal']
        assert len(raw)==row.raw and len(lead)==row.hits and len(fa)==row.false
        assert len(blocked)==row.blocked and len(empty)==row.raw_bad
        assert sum(v >= 1 for v in lead.values())==row.early
        assert len(fa-refs[0][2])==row.new_false and len(refs[0][2]-fa)==row.gone_false
        for e in f['events']:
            before = refs[0][1].get(e,-1)
            after = lead.get(e,-1)
            if before!=after:
                records.append(dict(case=fold.case,year=fold.year,rule=fold.rule,
                                    crossing=str(f['time'][e].astype('datetime64[h]')),
                                    asof_h=before,lead_h=after))
    pd.DataFrame(records).to_csv(out/'changes.csv',index=False,lineterminator='\n')
    print('44 series checked,',len(records),'event changes')


if __name__ == '__main__':
    cache,source,work,out = map(Path,sys.argv[1:])
    verify((cache,source,work),out)
