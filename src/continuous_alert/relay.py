"""One-hour delay. Additional alert sources, frozen development and review logic."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

PREV = Path(__file__).resolve().parents[1]/'hour_delay'
sys.path.insert(0,str(PREV))
import one_hour
from one_hour import DEV, FIELDS, save, evaluate, failure, rank, signal, verdict

LIMITS = (range(1001),range(-100,301),range(101),range(101),range(-200,1001),range(-200,1001))
DOMAIN = (range(6),range(4),range(102),range(101),range(5),range(21),
          range(1001),range(102),range(101),(*range(-100,101),999))
TRIALS = ((6,-10),(6,10),(7,-5),(7,5))


def canonical(row):
    if (type(row) is list and len(row)==11 and all(type(v) is int for v in row)
            and all(v in d for v,d in zip(row,DOMAIN)) and row[-1] in LIMITS[row[0]]):
        return tuple(row)


def parse(text, family):
    items = json.loads(text)
    if type(items) is not list or len(items)>12:
        raise ValueError('Expected at most 12 numeric policies')
    return list(dict.fromkeys(t for x in items if type(x) is list
                              and (t := canonical([family,*x])) is not None))


def expand(fold,inputs,k):
    *_,ok,v,gate = inputs
    u = fold.p['direct25']
    wind = fold.f['wind']
    x = fold.f['x']
    e = wind['speed'][:,:3]*np.maximum(0,-wind['bz'][:,:3])/1000
    inc = np.where(ok & np.r_[False,ok[:-1]],np.diff(v,prepend=0)*1000,-np.inf)
    stamps = fold.f['time'][fold.f['issue']]
    adjacent = np.r_[False, np.diff(stamps) == np.timedelta64(1, 'h')]
    evidence = (u*1000,(e[:,0]-e[:,1:].mean(axis=1))*10,x[:,41],x[:,31],inc,(v-u)*1000,
                e[:,1],e[:,0],adjacent)
    return (*inputs,k,evidence)


def annual(paths,years,rules):
    row = json.loads((PREV/'tables'/'frozen.json').read_text())['best']['params']
    saved = pd.read_csv(PREV/'tables'/'warnings.csv').set_index(['year','rule','model'])
    for fold,inputs,refs in one_hour.annual(paths,years,rules):
        k = one_hour.mask(inputs,row)
        c = evaluate(fold,'proposal',k)[0]
        ref = saved.loc[fold.year,fold.rule,'proposal']
        assert all(c[key]==ref[key] for key in FIELDS)
        yield fold,expand(fold,inputs,k),refs


def mask(inputs,row):
    a,j,p,b,q,r,m,h,ok,v,gate,k,evidence = inputs
    family,base,dr,dq,shield,source,minimum,ar,aq,offset,cut = row
    seed = (a,j,k,j|k)[base]
    keep = seed & (r<dr/100) & (q>=dq/100)
    keep |= (False,seed&(v>=.95)&(r<.35),a&(v>=.98)&(r<.10),
             a&(v>=.97)&(evidence[0]>=970)&(r<.20),a&gate&(r<.20))[shield]
    mode = source
    if mode >= 17:
        source = 1
    elif mode >= 11:
        source = (1, 7, 10)[(mode - 11) % 3]
    silent = ~(a|j|p|b)
    if source < 6:
        add = (ok,silent,a&~j,p|b,~j,gate)[source]
    else:
        _,delta,low,cross,_,_,prior,now = evidence[:8]
        support = (prior>=1,low>=10,cross>=10,
                   (prior>=1)|(low>=10)|(cross>=10),
                   (delta>=25)|((now>=1)&((low>=20)|(cross>=20))))
        add = silent & support[source-6]
    extra = add & (v>=minimum/1000) & (r<ar/100) & (q>=aq/100) & (evidence[family]>=cut)
    if offset!=999:
        extra &= m+offset*h/100 > -50
    if mode >= 17:
        # Contemporaneous corroboration. Never release a held candidate later.
        _, _, low, cross, _, _, prior, now, adjacent = evidence
        usable = adjacent & np.r_[False, ok[:-1]]
        wind_up = (now >= 1) & (now > prior)
        low_up = (low >= 10) & (low > np.r_[0., low[:-1]])
        cross_up = (cross >= 10) & (cross > np.r_[0., cross[:-1]])
        ground_up = low_up | cross_up
        support = (wind_up, ground_up, wind_up & ground_up, wind_up | ground_up)[mode - 17]
        extra &= gate | (q >= .50) | (usable & support)
    elif mode >= 11:
        # Only a genuinely new, off-window proposal may be held for one tick.
        hold = ok & extra & ~keep & ~gate & (q < .50)
        extra = extra & ~hold
        if mode <= 13:
            release = evidence[8] & np.r_[False, hold[:-1]] & silent
            release &= (q >= np.r_[0., q[:-1]]) & (v >= minimum/1000) & (r < ar/100)
            if offset != 999:
                release &= m + offset*h/100 > -50
            extra |= release
    return ok & (keep|extra)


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
