"""Cross-check selected policy hour by hour. Offline caches required."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

from one_hour import annual, mask
from reasons import audit


def scalar(inputs, row):
    src, base, aq, ar, offset, dr, dq, confirm, minimum, shield = row
    prior = None
    for a,j,p,b,q,r,m,h,ok,v,gate in zip(*inputs):
        if not ok:
            prior = None
            yield False
            continue
        keep = a if base==0 else j if base==1 else (a or j)
        protect = (shield==1 and m-h<=-50<m+h and r<.50
                   or shield==2 and v>=.95 and r<.35
                   or shield==3 and q>=.75 and r<.80
                   or shield==4 and gate and r<.50)
        keep = keep and (protect or (r<dr/100 and q>=dq/100))
        source = (p,b,p or b,p and b,j,p or j,True,p and not a,a or p,False)[src]
        extra = source and q>=aq/100 and r<ar/100 and v>=minimum/100
        if offset!=999 and not m+h*offset/100>-50:
            extra = False
        if confirm and extra:
            extra = (confirm==3 and q>=.80 or confirm==4 and v>=.90
                     or confirm==6 and r<.10 and q>=.50)
            if prior:
                last,oldq,oldv,oldm,seed = prior
                extra = (extra or confirm in (1,3,4) and last or confirm==2 and q>oldq
                         or confirm==5 and q>oldq and v>=oldv or confirm==7 and seed
                         or confirm==8 and m<oldm and v>oldv)
        yield bool(keep or extra)
        prior = source,q,v,m,a or j


def paired(table):
    indices = np.random.default_rng(42).integers(0,10,(5000,10))
    for rule,g in table[table.year<2025].groupby('rule'):
        def select(name):
            part = g[g.model==name].set_index('year').sort_index()
            assert list(part.index)==list(range(2015,2025))
            return part
        for model in ('asof','previous'):
            for metric in ('early','hits','false','raw_bad','blocked'):
                delta = (select('proposal')[metric]-select(model)[metric]).to_numpy()
                lo,hi = np.percentile(delta[indices].sum(axis=1),[2.5,97.5])
                yield dict(rule=rule,reference=model,metric=metric,total=delta.sum(),
                           lo=lo,hi=hi,ex2024=delta[:-1].sum(),positive=int((delta>0).sum()),
                           negative=int((delta<0).sum()),min_leave=delta.sum()-max(delta))


def partition(fold,inputs,active,lead,name):
    f = fold.f
    a,j,p,b,_,_,_,_,ok,_,_ = inputs
    sources = set(f['issue'][(a|j|p|b)&ok])
    valid = set(f['issue'][ok])
    raw = set(f['issue'][active])
    result = dict(early=0,blocked=0,filtered=0,no_source=0,no_clock=0)
    for e in f['events']:
        window = {e-1,e-2}
        if lead.get(e,-1)>0:
            result['early'] += 1
        elif window & raw:
            result['blocked'] += 1
        elif window & sources:
            result['filtered'] += 1
        elif window & valid:
            result['no_source'] += 1
        else:
            result['no_clock'] += 1
    assert sum(result.values())==len(f['events'])
    return dict(year=fold.year,model=name,**result)


def verify(paths,out):
    expected = pd.read_csv(out/'warnings.csv')
    summary = expected.set_index(['rule','year','model'])
    row = json.loads((out/'frozen.json').read_text())['best']['params']
    events,changes,causes = [],[],[]
    hours = 0
    for fold,inputs,refs in annual(paths,range(2015,2026),('cool3','merge24')):
        f = fold.f
        active = np.array(list(scalar(inputs,row)))
        assert np.array_equal(active,mask(inputs,row))
        hours += len(active)
        raw = f['issue'][active].tolist()
        lead,fa,empty,blocked = audit(f['events'].tolist(),raw,fold.rule)
        record = summary.loc[fold.rule,fold.year,'proposal']
        assert len(raw)==record.raw and len(lead)==record.hits and len(fa)==record.false
        assert len(blocked)==record.blocked and len(empty)==record.raw_bad
        assert sum(v>=1 for v in lead.values())==record.early
        for prefix,(_,base,alarms) in zip(('a','j'),refs):
            assert len(fa-alarms)==record[prefix+'_new_false']
            assert len(alarms-fa)==record[prefix+'_gone_false']
            assert sum(v>0>=base.get(e,-1) for e,v in lead.items())==record[prefix+'_gained']
            assert sum(v>0>=lead.get(e,-1) for e,v in base.items())==record[prefix+'_lost']
        a,j = refs
        if fold.rule=='cool3':
            # Retrospective checks of the two event explanations, after selection.
            if fold.year in (2015,2024):
                first,jump,p,b,q,r,m,h,ok,v,_ = inputs
                target = '2015-02-02T04' if fold.year==2015 else '2024-05-10T18'
                i, = np.flatnonzero(f['time'][f['issue']].astype('datetime64[h]')==np.datetime64(target))
                assert ok[i] and ok[i-1] and not jump[i] and not (b[i] or p[i])
                assert r[i]<.06 and v[i]>=.97 and m[i]-.76*h[i]>-50
                if fold.year==2015:
                    assert not first[i] and jump[i-1] and q[i]>=.64 and active[i]
                else:
                    assert first[i] and q[i]<.20 and not (first[i-1] or jump[i-1] or active[i])
            for name,signal,times in [('asof',inputs[0],a[1]),('previous',inputs[1],j[1]),
                                      ('proposal',active,lead)]:
                detail = partition(fold,inputs,signal,times,name)
                line = summary.loc[fold.rule,fold.year,name]
                assert detail['early']==line.early and detail['blocked']==line.blocked
                causes.append(detail)
        def stamp(i):
            return str(f['time'][i].astype('datetime64[h]'))
        for e in f['events']:
            times = [d.get(e,-1) for d in (a[1],j[1],lead)]
            if min(times)!=max(times):
                events.append([fold.year,fold.rule,stamp(e),*times])
        for t in sorted(fa|a[2]|j[2]):
            flags = [t in d for d in (a[2],j[2],fa)]
            if not all(flags):
                changes.append([fold.year,fold.rule,stamp(t),*flags,t in fold.calendar.gate])
    assert pd.read_csv(out/'changes.csv').values.tolist()==events
    assert pd.read_csv(out/'false_changes.csv').values.tolist()==changes
    pd.DataFrame(causes).to_csv(out/'partition.csv',index=False,lineterminator='\n')
    pd.DataFrame(paired(expected)).to_csv(out/'paired.csv',index=False,lineterminator='\n')
    print(hours,'hour/rule checks,',len(events),'event and',len(changes),'false alert changes')


if __name__ == '__main__':
    cache,source,work,out = map(Path,sys.argv[1:])
    verify((cache,source,work),out)
