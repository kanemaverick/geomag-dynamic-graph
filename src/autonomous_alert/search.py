"""Bounded policy search on pre-2022 feedback only. No generated code is run."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

PREV = Path(__file__).resolve().parents[1]/'uncertain_alert'
sys.path.insert(0,str(PREV))
from policy_bands import Replay, save
from replay_bands import MAIN, evaluate

DEV = range(2015,2022)
LATE = range(2022,2025)
DOMAIN = [range(7),range(3),(0,10,20,30,40,50,60,70,80,90,95),
          (5,10,20,35,50,65,80,95,101),(-100,-50,0,50,100,999),
          (20,35,50,65,80,95,101),(0,5,10,20,30,40,50),range(5)]
FIELDS = ('early','hits','false','raw_bad','g_false','other_false')


def canonical(row):
    if (type(row) is not list or len(row) != 8 or
            any(type(v) is not int or v not in domain for v,domain in zip(row,DOMAIN))):
        return None
    if row[0] == 6:
        return (6,row[1],0,5,0,row[5],row[6],0)
    return tuple(row)


def parse(text):
    rows = json.loads(text)
    if type(rows) is not list or len(rows) > 12:
        raise ValueError('Expected at most 12 policies')
    return list(dict.fromkeys(t for row in rows if (t := canonical(row)) is not None))


def mask(inputs, row):
    a,t,p,b,q,r,m,h,ok = inputs
    src,base,aq,ar,offset,dr,dq,confirm = row
    keep = (a,t,a|t)[base] & (r < dr/100) & (q >= dq/100)
    if src == 6:
        return keep
    source = (p,b,p|b,p&b,t,p|t)[src]
    extra = source & (q >= aq/100) & (r < ar/100)
    if offset != 999:
        extra &= m+offset*h/100 > -50
    if confirm:
        prev = np.r_[False, source[:-1]]
        valid = np.r_[False,ok[:-1]] & ok
        last = np.r_[0.,q[:-1]]
        check = (None,valid & prev,valid & (q>last),(valid & prev) | (q>=.80),
                 valid & (q>=last) & (r<.35))[confirm]
        extra &= check
    return ok & (keep | extra)


def clocks(paths,years,rules):
    locks = pd.read_csv(PREV/'tables'/'locked.csv',float_precision='round_trip')
    ref = pd.read_csv(PREV/'tables'/'warnings.csv').set_index(['case','year','rule','model'])
    for case in MAIN:
        for year in years:
            fold = Replay(*paths,case,year)
            for rule in rules:
                fold.set_rule(rule)
                use = fold.use
                assert np.array_equal(use,fold.f['ok']) and np.all(np.diff(fold.f['issue'])==1)
                def expand(v):
                    result = np.zeros(len(use),dtype=v.dtype)
                    result[use] = v
                    return result
                sub = locks[(locks.case==case)&(locks.year==year)&(locks.rule==rule)
                            &(locks.arm=='station')&(locks.model=='three')].iloc[0]
                z = fold.arms['station']
                t = fold.policy('station','three',sub.cut,sub.fallback)
                inputs = (fold.raw['asof'],t,expand(z['point']),expand(z['band']),
                          expand(z['score']),fold.p['risk'],expand(z['level']),
                          expand(z['hi']-z['level']),use)
                refs = []
                for i,name in enumerate(('asof','station_three')):
                    before = evaluate(fold,name,inputs[i])
                    orig = ref.loc[case,year,rule,name]
                    assert all(before[0][k]==orig[k] for k in FIELDS)
                    refs.append(before)
                yield fold,inputs,refs


def failure(d):
    return min(d['early'],d['hits']) < 0 or max(d['g_false'],d['other_false'],d['raw_bad']) > 0


def score(dev,row):
    scores = []
    for case in MAIN:
        d = []
        for fold,inputs,refs in dev:
            if fold.case != case:
                continue
            active = mask(inputs,row)
            if active.sum()>104:
                return None
            m = evaluate(fold,'proposal',active)[0]
            a,t = refs[0][0],refs[1][0]
            delta = {k:int(m[k]-a[k]) for k in FIELDS}
            d.append(dict(**delta, bad=int(failure(delta)), gain=int(m['early']>a['early']),
                          lost=int(m['early']<a['early']), more=int(m['false']>a['false']),
                          below=int(m['hits']<a['hits']), over=int(m['raw_bad']>a['raw_bad']),
                          te=int(m['early']-t['early']), th=int(m['hits']-t['hits']),
                          tf=int(m['false']-t['false'])))
        assert len(d)==len(DEV)
        scores.append({key:sum(x[key] for x in d) for key in d[0]})
    return scores


def rank(s):
    return (-sum(v['bad'] for v in s),min(v['gain'] for v in s),
            min(v['early'] for v in s),sum(v['early'] for v in s),
            -sum(v['false'] for v in s),-sum(v['raw_bad'] for v in s))


def signal(s):
    return all(v['bad']==0 and v['gain']>=2 and v['early']>=3 and
               v['te']>0 and v['th']>=0 and v['tf']<=0 for v in s)


def evolve(paths,propose,out):
    out.mkdir(parents=True,exist_ok=True)
    dev = list(clocks(paths,DEV,['cool3']))
    records, seen, best, flat = [], set(), None, 0
    stop = 'generation_cap'
    for gen in range(1,9):
        rows = propose(gen,records)
        if rows is None:
            stop = 'budget_or_stop'
            break
        archive = []
        prev = best
        for row in rows:
            if row in seen:
                continue
            seen.add(row)
            result = score(dev,row)
            archive.append(list(row))
            if result is None:
                continue
            item = dict(gen=gen,params=list(row),scores=result)
            records.append(item)
            if best is None or rank(result)>rank(best['scores']):
                best = item
        with (out/f'g{gen}.json').open('x') as f:
            json.dump(archive,f)
        if best is None:
            raise ValueError('No valid policy')
        flat = flat+1 if prev is best else 0
        print('Generation',gen,'unique',len(seen),'eligible',len(records),
              'leader',rank(best['scores']),flush=True)
        if signal(best['scores']):
            stop='review_signal'
            break
        if gen>=5 and flat>=3:
            stop='plateau'
            break
    if best is None:
        raise ValueError('No completed generation')
    with (out/'frozen.json').open('x') as f:
        json.dump(dict(best=best,stop=stop,unique=len(seen)),f,indent=2)
    save([dict(gen=r['gen'],params=' '.join(map(str,r['params'])),case=case,**v)
          for r in records for case,v in zip(MAIN,r['scores'])],out/'development.csv')
    return best


def confirm(paths,out):
    frozen = json.loads((out/'frozen.json').read_text())
    row = frozen['best']['params']
    assert canonical(row)==tuple(row)
    summary = []
    for fold,inputs,refs in clocks(paths,range(2015,2026),('cool3','merge24')):
        result = evaluate(fold,'proposal',mask(inputs,row))
        base = refs[0]
        before = {e for e,h in base[1].items() if h>0}
        for label,(c,lead,fa) in zip(('asof','station_three','proposal'),[*refs,result]):
            early = {e for e,h in lead.items() if h>0}
            summary.append(dict(case=fold.case,year=fold.year,rule=fold.rule,model=label,
                                **c,gained=len(early-before),lost=len(before-early),
                                new_false=len(fa-base[2]),gone_false=len(base[2]-fa)))
    save(summary,out/'warnings.csv')
    return verdict(pd.DataFrame(summary),frozen)


def verdict(w,frozen):
    passed = signal(frozen['best']['scores'])
    for case in MAIN:
        sub = w[(w.case==case)&(w.rule=='cool3')&(w.year<2025)]
        def annual(name):
            g = sub[sub.model==name].set_index('year')
            assert sorted(g.index)==list(range(2015,2025))
            return g[list(FIELDS)+['raw']]
        a,t,c = map(annual,('asof','station_three','proposal'))
        gap = c-a
        passed &= (not any(failure(d) for d in gap.to_dict('records'))
                   and gap.loc[list(LATE),'early'].sum()>0 and gap.early.sum()>=5
                   and c.early.sum()>t.early.sum() and c.hits.sum()>=t.hits.sum()
                   and c.false.sum()<=t.false.sum() and c.raw.max()<=104)
    return bool(passed)


if __name__ == '__main__':
    cache,source,work,out = map(Path,sys.argv[1:])
    def proposals(gen,records):
        file = Path(__file__).with_name('tables')/f'g{gen}.json'
        return parse(file.read_text()) if file.exists() else None
    evolve((cache,source,work),proposals,out)
    print('Independent review signal:',confirm((cache,source,work),out))
