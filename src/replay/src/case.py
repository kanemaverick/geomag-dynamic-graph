"""Matched event contrast kept separate from continuous risk scores."""
import sys
from pathlib import Path
from scores import np,OUT,LAG
from y2005 import match,write_rows,report,check,ORIGIN
from summary import bootstrap,groups_for_summary,BASE,COMP


def run(path):
    pairs=match(path)
    with np.load(OUT/"cache.npz",allow_pickle=False) as f:
        end=(pairs[:,:,None]+LAG)//5
        n,den,edges=[f[k][end] for k in ("sites","den","edges")]
    groups=groups_for_summary(den,n)
    use=groups["night"][1]&groups["day"][1]
    dates=np.datetime64("2005-01-01")+pairs[use,0].astype("timedelta64[m]")
    stats=[]
    terms=[]
    for r in range(3):
        val=edges[use,:,:,0,r]/den[use,:,:,0,r]
        effect=val[:,:,COMP["pre"]].mean(2)-val[:,:,BASE].mean(2)
        terms.append(effect[:,0]-effect[:,1])
    terms.append(terms[1]-terms[2])
    x=np.stack(terms,axis=-1)*100
    days,months=[dates.astype("datetime64["+unit+"]") for unit in ("D","M")]
    day=bootstrap(x,days)
    month=bootstrap(x,months)
    for i,r in enumerate(("all","night","day","night_minus_day")):
        stats.append(dict(region=r,n=len(x),days=len(np.unique(days)),months=len(np.unique(months)),
                          did_pp=day[0,i],day_low_pp=day[1,i],day_high_pp=day[2,i],
                          month_low_pp=month[1,i],month_high_pp=month[2,i]))
    write_rows("case_effects.csv",stats)
    agg=[]
    for i in range(len(pairs)):
        row=dict(id=f"P{i+1:04d}",night=int(groups["night"][1][i]),day=int(groups["day"][1][i]),both=int(use[i]))
        for r,name in enumerate(("all","night","day")):
            row["min_sites_"+name]=n[i,:,:,:,r].min()
            for a,arm in enumerate(("event","control")):
                v=edges[i,a,:,0,r]
                d=den[i,a,:,0,r]
                row[arm+"_"+name+"_change"]=(np.mean(v[COMP["pre"]]/d[COMP["pre"]])-np.mean(v[BASE]/d[BASE])) if use[i] else ""
        agg.append(row)
    write_rows("case_inclusion.csv",agg)
    print(stats[-1])


if __name__=="__main__":
    run(Path(sys.argv[1]))
