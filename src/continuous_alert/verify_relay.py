"""Audit generated tables from an archived development stream, without a model service."""
from pathlib import Path
import json
import sys
import numpy as np
from relay import annual, DEV, canonical, measure, rank, confirm, mask, evaluate
from reasons import audit


def scalar(inputs,row):
    family,base,dr,dq,shield,source,minimum,ar,aq,offset,cut = row
    *streams,evidence = inputs
    mode = source
    if mode >= 17:
        source = 1
    elif mode >= 11:
        source = {11: 1, 12: 7, 13: 10, 14: 1, 15: 7, 16: 10}[mode]
    pending = None
    for i, values in enumerate(zip(*streams,evidence[0],evidence[family])):
        a,j,p,b,q,r,m,h,ok,v,gate,k,u,ev = values
        if not ok:
            pending = None
            yield False
            continue
        seed = (a,j,k,j or k)[base]
        keep = seed and r<dr/100 and q>=dq/100
        if shield==1 and seed and v>=.95 and r<.35:
            keep = True
        if shield==2 and a and v>=.98 and r<.1:
            keep = True
        if shield==3 and a and v>=.97 and u>=970 and r<.2:
            keep = True
        if shield==4 and a and gate and r<.2:
            keep = True
        silent = not (a or j or p or b)
        if source < 6:
            eligible = (True,silent,a and not j,p or b,not j,gate)[source]
        else:
            change,low,cross,prior,now = (evidence[t][i] for t in (1,2,3,6,7))
            if source==6:
                eligible = prior>=1
            elif source==7:
                eligible = low>=10
            elif source==8:
                eligible = cross>=10
            elif source==9:
                eligible = prior>=1 or low>=10 or cross>=10
            else:
                eligible = change>=25 or (now>=1 and (cross>=20 or low>=20))
            eligible = silent and eligible
        extra = (eligible and v>=minimum/1000 and r<ar/100 and q>=aq/100
                 and (offset==999 or m+h*offset/100>-50) and ev>=cut)
        if mode >= 17:
            if extra and not gate and not (q >= .50):
                extra = False
                if i and evidence[8][i] and streams[8][i-1]:
                    wind = evidence[7][i] >= 1 and evidence[7][i] > evidence[6][i]
                    ground = any(series[i] >= 10 and series[i-1] < series[i]
                                 for series in (evidence[2], evidence[3]))
                    extra = {17: wind, 18: ground, 19: wind and ground, 20: wind or ground}[mode]
        elif mode >= 11:
            due = (pending is not None and evidence[8][i] and silent and q >= pending
                   and v >= minimum/1000 and r < ar/100
                   and (offset == 999 or m+h*offset/100 > -50))
            pending = None
            if extra and not keep and not gate and q < .50:
                if mode <= 13:
                    pending = q
                extra = False
            extra = extra or due
        yield bool(keep or extra)


def replay(paths,stream,out):
    dev = list(annual(paths,DEV,('cool3',)))
    seen = set()
    leader = None
    evaluated = {}
    generations = 0
    for line in stream.read_text(encoding='utf-8').splitlines():
        generations += 1
        g = json.loads(line)
        assert len(g['rows'])<=12
        for item in g['rows']:
            assert item['gen']==generations
            row = canonical(item['params'])
            assert row and row not in seen and row[0]==g['family']
            seen.add(row)
            result = measure(dev,row)
            assert result==item['scores']
            if result and (leader is None or rank(result)>rank(leader['scores'])):
                leader = item
        evaluated[generations] = leader,len(seen)
    print(generations,'generations,',len(seen),'unique proposals')
    if not out:
        return
    out.mkdir(exist_ok=False)
    for folder in sorted(stream.parent.glob('b[0-9][0-9][0-9][0-9]')):
        locked = json.loads((folder/'frozen.json').read_text())
        assert evaluated[locked['through']]==(locked['best'],locked['unique'])
        if not locked['new']:
            continue
        dest = out/folder.name
        dest.mkdir()
        (dest/'frozen.json').write_bytes((folder/'frozen.json').read_bytes())
        passed = confirm(paths,dest)
        for key in ('changes','false_changes','warnings'):
            assert (dest/(key+'.csv')).read_bytes()==(folder/(key+'.csv')).read_bytes()
        row = locked['best']['params']
        for fold,inputs,_ in annual(paths,range(2015,2026),('cool3','merge24')):
            active = np.array(list(scalar(inputs,row)))
            assert np.array_equal(active,mask(inputs,row))
            c,lead,fa = evaluate(fold,'proposal',active)
            raw = fold.f['issue'][active].tolist()
            hits,false,empty,blocked = audit(fold.f['events'].tolist(),raw,fold.rule)
            assert lead==hits and fa==false
            assert len(empty)==c['raw_bad'] and len(blocked)==c['blocked']
        print(folder.name,'passed criteria:',passed)


if __name__=='__main__':
    cache,source,work,stream,*args = map(Path,sys.argv[1:])
    replay((cache,source,work),stream,args[0] if args else None)
