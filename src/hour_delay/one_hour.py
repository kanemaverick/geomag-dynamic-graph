"""One-hour Dst delay. Only fixed integer policies are accepted from the proposer."""
from pathlib import Path
from itertools import islice
import sys
import json
import numpy as np
import pandas as pd

PREVIOUS = Path(__file__).resolve().parents[1]/'autonomous_alert'
sys.path.insert(0,str(PREVIOUS))
import search as previous
from search import DEV, LATE, clocks, failure, FIELDS, save, evaluate

DOMAIN = (range(10),range(3),range(101),range(102),(*range(-100,101),999),
          range(102),range(101),range(9),range(101),range(5))
TRIALS = ((2,-5),(2,5),(3,-5),(3,5))
GENS = 24


def canonical(row):
    if (type(row) is not list or len(row)!=10 or
            any(type(x) is not int or x not in d for x,d in zip(row,DOMAIN))):
        return None
    if row[0]==9:
        return (9,row[1],0,0,0,row[5],row[6],0,0,row[9])
    return tuple(row)


def parse(text):
    rows = json.loads(text)
    if type(rows) is not list or len(rows)>12:
        raise ValueError('Expected at most 12 policies')
    return list(dict.fromkeys(t for row in rows if (t := canonical(row)) is not None))


def mask(inputs, row):
    a,j,p,b,q,r,m,h,ok,v,gate = inputs
    src,base,aq,ar,offset,dr,dq,confirm,minimum,shield = row
    seed = (a,j,a|j)[base]
    protect = (False,(m-h<=-50)&(m+h>-50)&(r<.50),(v>=.95)&(r<.35),
               (q>=.75)&(r<.80),gate&(r<.50))[shield]
    keep = seed & (((r<dr/100)&(q>=dq/100)) | protect)
    if src==9:
        return ok & keep
    source = (p,b,p|b,p&b,j,p|j,ok,p&~a,a|p)[src]
    extra = source & (q>=aq/100) & (r<ar/100) & (v>=minimum/100)
    if offset!=999:
        extra &= m+offset*h/100 > -50
    if confirm:
        def lag(x):
            return np.r_[False,x[:-1]]
        valid = lag(ok) & ok
        prior = valid & lag(source)
        qr = valid & (q>lag(q))
        extra &= (None,prior,qr,prior|(q>=.80),prior|(v>=.90),qr&(v>=lag(v)),
                  (r<.10)&(q>=.50),valid&lag(a|j),valid&(m<lag(m))&(v>lag(v)))[confirm]
    return ok & (keep|extra)


def annual(paths, years, rules):
    row = json.loads((PREVIOUS/'tables'/'frozen.json').read_text())['best']['params']
    saved = pd.read_csv(PREVIOUS/'tables'/'warnings.csv').set_index(['case','year','rule','model'])
    for fold,inputs,refs in islice(clocks(paths,years,rules),len(years)*len(rules)):
        assert fold.case=='dst1'
        old = previous.mask(inputs,row)
        prev = evaluate(fold,'proposal',old)
        ref = saved.loc['dst1',fold.year,fold.rule,'proposal']
        assert all(prev[0][key]==ref[key] for key in FIELDS)
        new = (inputs[0],old,*inputs[2:],fold.p['direct43'],fold.f['gate'])
        yield fold,new,(refs[0],prev)


def score(dev,row):
    diffs = []
    for fold,inputs,refs in dev:
        active = mask(inputs,row)
        a,j = refs[0][0],refs[1][0]
        if active.sum()>104:
            return None
        c = fold.evaluate(active,'proposal')[0]
        d = {k:int(c[k]-a[k]) for k in FIELDS}
        diffs.append(dict(**d,bad=int(failure(d)),gain=int(d['early']>0),lost=int(d['early']<0),
                          more=int(d['false']>0),below=int(d['hits']<0),over=int(d['raw_bad']>0),
                          jbad=int(c['false']>j['false']),je=int(c['early']-j['early']),
                          jh=int(c['hits']-j['hits']),jf=int(c['false']-j['false'])))
    assert len(diffs)==7
    s = {k:sum(d[k] for d in diffs) for k in diffs[0]}
    s['leave'] = s['early']-max(d['early'] for d in diffs)
    return s


def perturb(row,i,step):
    v = list(row)
    v[i] = max(0,min(max(DOMAIN[i]),v[i]+step))
    return canonical(v)


def measure(dev,row):
    s = score(dev,row)
    if s is None:
        return None
    passed = 0
    for i,step in TRIALS:
        v = perturb(row,i,step)
        alt = s if v==row else score(dev,v)
        passed += int(alt is not None and alt['bad']==0)
    s['stable'] = passed
    return s


def rank(s):
    return (-s['bad'],-s['jbad'],s['gain'],s['stable'],s['leave'],
            s['early'],s['hits'],-s['false'],-s['raw_bad'])


def signal(s):
    return (s['bad']==s['jbad']==0 and s['gain']>=3 and s['early']>=5
            and s['jh']>=0 and s['stable']>=3)


def evolve(paths,propose,out):
    out.mkdir(parents=True,exist_ok=True)
    dev = list(annual(paths,DEV,('cool3',)))
    records,seen,best,flat = [],set(),None,0
    stop = 'generation_cap'
    for gen in range(1,GENS+1):
        rows = propose(gen,records)
        if rows is None:
            stop='budget_or_stop'
            break
        archive = []
        before = best
        for row in rows:
            if row in seen:
                continue
            seen.add(row)
            result = measure(dev,row)
            archive.append(list(row))
            if result is None:
                continue
            item = dict(gen=gen,params=list(row),scores=result)
            records.append(item)
            if best is None or rank(result)>rank(best['scores']):
                best = item
        with (out/f'g{gen}.json').open('x') as file:
            json.dump(archive,file)
        if best is None:
            raise ValueError('No valid policy')
        flat = flat+1 if before is best else 0
        print('Generation',gen,'unique',len(seen),'eligible',len(records),
              'leader',rank(best['scores']),flush=True)
        if signal(best['scores']):
            stop='review_signal'
            break
        if gen>=12 and flat>=5:
            stop='plateau'
            break
    if best is None:
        raise ValueError('No completed generation')
    with (out/'frozen.json').open('x') as file:
        json.dump(dict(best=best,stop=stop,unique=len(seen)),file,indent=2)
    save([dict(gen=r['gen'],params=' '.join(map(str,r['params'])),**r['scores'])
          for r in records],out/'development.csv')
    return best


def confirm(paths,out):
    frozen = json.loads((out/'frozen.json').read_text())
    row = frozen['best']['params']
    assert canonical(row)==tuple(row)
    summary,changes,alerts = [],[],[]
    for fold,inputs,refs in annual(paths,range(2015,2026),('cool3','merge24')):
        f = fold.f
        def stamp(t):
            return str(f['time'][t].astype('datetime64[h]'))
        result = evaluate(fold,'proposal',mask(inputs,row))
        a,j = refs
        for label,(c,lead,fa) in zip(('asof','previous','proposal'),[a,j,result]):
            early = {e for e,h in lead.items() if h>0}
            extra = {}
            for key,base in zip(('a','j'),refs):
                prev = {e for e,h in base[1].items() if h>0}
                extra.update({key+'_gained':len(early-prev),key+'_lost':len(prev-early),
                              key+'_new_false':len(fa-base[2]),key+'_gone_false':len(base[2]-fa)})
            summary.append(dict(year=fold.year,rule=fold.rule,model=label,**c,**extra))
        for e in f['events']:
            values = [k[1].get(e,-1) for k in (a,j,result)]
            if len(set(values))>1:
                changes.append(dict(year=fold.year,rule=fold.rule,crossing=stamp(e),
                                    asof_h=values[0],previous_h=values[1],lead_h=values[2]))
        for t in sorted((a[2]^result[2])|(j[2]^result[2])):
            alerts.append(dict(year=fold.year,rule=fold.rule,issue=stamp(t),baseline=t in a[2],
                               previous=t in j[2],proposal=t in result[2],post=t in fold.calendar.gate))
    save(summary,out/'warnings.csv')
    save(changes,out/'changes.csv')
    save(alerts,out/'false_changes.csv')
    return verdict(pd.DataFrame(summary),frozen)


def verdict(w,frozen):
    sub = w[(w.rule=='cool3')&(w.year<2025)]
    def table(name):
        g = sub[sub.model==name].set_index('year')
        assert sorted(g.index)==list(range(2015,2025))
        return g[list(FIELDS)+['raw']]
    a,j,c = map(table,('asof','previous','proposal'))
    gap = c-a
    return bool(signal(frozen['best']['scores']) and not any(failure(d) for d in gap.to_dict('records'))
                and gap.loc[list(LATE),'early'].sum()>0 and (c.false<=j.false).all()
                and c.early.sum()>=j.early.sum()+3 and c.hits.sum()>=j.hits.sum() and c.raw.max()<=104)


if __name__ == '__main__':
    cache,source,work,out = map(Path,sys.argv[1:])
    def proposals(gen,records):
        file = Path(__file__).with_name('tables')/f'g{gen}.json'
        return parse(file.read_text()) if file.exists() else None
    evolve((cache,source,work),proposals,out)
    print('Independent review signal:',confirm((cache,source,work),out))
