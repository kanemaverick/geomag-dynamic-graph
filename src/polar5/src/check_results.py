"""Independent fixed-date and scalar checks against the compressed source arrays."""
from __future__ import annotations
import csv
import bisect
import sys
from pathlib import Path
from network import load_data, pearson, np
from catalog import check, report, OUT, LAG
from test_network import direct


def validate_inputs(path, pairs, origin, stop):
    # Rebuild a minute mask independently, read the last phase before and first
    # transition after the sample. A pending final phase is not extrapolated.
    t,ph,fl,star=[],[],[],[]
    with path.open() as f:
        for row in list(csv.reader(f))[1:]:
            stamp=np.datetime64(row[0][:10].replace("/","-")+"T"+row[0][11:16])
            t.append(int((stamp-origin)/np.timedelta64(1,"m")))
            ph.append(int(row[1]))
            fl.append(int(row[2]))
            star.append("*" in "".join(row))
    minutes=int((stop-origin)/np.timedelta64(1,"m"))
    a=np.searchsorted(t,-200)-1
    b=np.searchsorted(t,minutes+180)+1
    check(not any(star[a:b]) and np.all(np.diff(t[a:b])>0), "uncertain catalog")
    when=np.arange(-180,minutes+181)
    status=np.array(ph[a:b])[np.searchsorted(t[a:b],when,side="right")-1]
    check(t[a] <= -180 and t[b-1] >= minutes+180,"context")
    for e,c in pairs:
        i=np.searchsorted(t[a:b],e)+a
        check(t[i]==e and ph[i]==2 and fl[i]==0 and ph[i-1]==1,"event")
        check(2 not in ph[bisect.bisect_right(t,e-180,a,i):i],"isolation")
        check(2 not in status[c+90:c+271],"control activity")
        x=origin+np.timedelta64(int(e),"m")
        y=origin+np.timedelta64(int(c),"m")
        check(str(x)[:7]==str(y)[:7] and x!=y and e%1440==c%1440,"control UT")
    check(np.min(np.diff(np.sort(pairs[:,1])))>=180,"spacing")


def direct_nets(N,mlt,offset,ends,cases):
    total=finite=missing=0
    error=0.
    i,j=np.triu_indices(N.shape[1],1)
    for k,e in enumerate(ends):
        x=N[e-13:e,:]
        m=np.array([v if np.isfinite(v) else ((e*5-3)/60 + a/15)%24
                    for v,a in zip(mlt[e-1],offset)])
        night=np.array([v<6 or v>=18 for v in m])
        for sig,z in enumerate((x[1:]-x[:-1],x[1:])):
            r=direct(z)
            actual=pearson(z[None])[0]
            np.testing.assert_allclose(actual,r,atol=1e-10,rtol=0.)
            ok=np.isfinite(r)
            if ok.any():
                error=max(error,float(np.max(np.abs(actual[ok]-r[ok]))))
            total+=len(r)
            finite+=int(ok.sum())
            missing+=int((~ok).sum())
            if k in cases:
                den,links,stations=cases[k]
                for region,mask in enumerate((ok,ok&night[i]&night[j],ok&~night[i]&~night[j])):
                    check(den[sig,region]==mask.sum(),"denominator")
                    check(stations[sig,region]==len(set(i[mask])|set(j[mask])),"stations")
                    for h,threshold in enumerate((.6,.7,.8)):
                        check(links[sig,region,h]==(r[mask]>=threshold).sum(),"threshold")
    return dict(signals_checked=len(ends)*2,pair_checks=total,finite=finite,undefined=missing,max_r_error=error)


def recompute_ci(pairs,den,links,stations):
    # Explicitly draw daily IDs, divide sums by the number of events actually drawn.
    days=pairs[:,0]//1440
    use=(stations>=10).all(axis=(1,2,3,4))
    effect=[]
    for region in [0,1,2]:
        n=den[...,0,region]
        rate=np.divide(links[...,0,region,1],n,out=np.full(n.shape,np.nan),where=n>0)
        changes=rate[:,:,[9,10,11]].mean(-1)-rate[:,:,[1,2,3,4,5]].mean(-1)
        effect.append(changes[:,0]-changes[:,1])
    with (OUT/"effects.csv").open() as f:
        row=next(r for r in csv.DictReader(f) if (r['year'],r['region'],r['epoch'],r['signal'],r['threshold'])==
                 ("all","all","pre","dN","0.7"))
    with (OUT/"sector_difference.csv").open() as f:
        sub=next(r for r in csv.DictReader(f) if (r["window"],r["signal"],r["threshold"])==("pre","dN","0.7"))
    results={}
    for name,values,days0,target,cols in [
            ("all",effect[0],days,row,("did","did_low","did_high")),
            ("night_minus_day",(effect[1]-effect[2])[use],days[use],sub,("night_minus_day","low","high"))]:
        dates,inv=np.unique(days0,return_inverse=True)
        sums=np.bincount(inv,weights=values)
        counts=np.bincount(inv)
        rng=np.random.default_rng(20261223)
        sample=[]
        for _ in range(5000):
            pick=rng.choice(len(dates),len(dates),replace=True)
            sample.append(sums[pick].sum()/counts[pick].sum())
        result=np.r_[values.mean(),np.quantile(sample,[.025,.975])]
        np.testing.assert_allclose(result,[float(target[k]) for k in cols],atol=1e-11,rtol=0.)
        results[name]=result.tolist()
    return results


def main(path):
    origin=np.datetime64("2006-01-01T00:00")
    with np.load(OUT/"counts.npz",allow_pickle=False) as d:
        pairs,den,links,stations=[d[k] for k in ("pairs","den","links","stations")]
    validate_inputs(path,pairs,origin,np.datetime64("2009-01-01T00:00"))
    N,mlt,off,_=load_data(Path("processed"))
    ends,cases=[],{}
    # All 29 lags on both arms of the fixed first and last pairs.
    for p in (0,-1):
        for a in range(2):
            for l,lag in enumerate(LAG):
                cases[len(ends)]=(den[p,a,l],links[p,a,l],stations[p,a,l])
                ends.append(np.searchsorted(np.arange(5,len(N)*5+1,5),pairs[p,a]+lag,side="right"))
    for s in ("2006-02-01T00:02","2007-01-01T00:04","2008-03-01T00:33"):
        ends.append(int((np.datetime64(s)-origin)/np.timedelta64(5,"m")))
    info=direct_nets(N,mlt,off,ends,cases)
    info.update(all_catalog_pairs_checked=len(pairs),month_boundary_windows=3,
                checked_cached_lags=len(cases),pre_dN_bootstrap=recompute_ci(pairs,den,links,stations))
    report("independent_checks.json",info)
    print(info)


if __name__=="__main__":
    main(Path(sys.argv[1]))
