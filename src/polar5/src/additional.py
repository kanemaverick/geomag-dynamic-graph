"""Post hoc region contrast and identical-valid-pair sensitivity. Leaves original tables intact."""
from __future__ import annotations

from network import np, LAG, load_data, BLOCK, THR, REGIONS, pearson, groups
from catalog import check, OUT, write_rows, report
from summary import bootstrap, contrasts, groups_for_summary, density, COMP, SIGNALS3, short
from pathlib import Path


def window_did(x):
    z=contrasts(x)[...,3]
    return np.stack([z[:,m].mean(1) for m in COMP.values()],axis=1)


def sector(pairs,den,links,stations):
    include=groups_for_summary(den,stations)
    take=include["night"][1]&include["day"][1]
    days=pairs[take,0]//1440
    dens=density(links[take],den[take])
    night=window_did(dens[:,:,:,:,1])
    day=window_did(dens[:,:,:,:,2])
    stat=bootstrap(night-day,days)
    rows=[]
    for j,window in enumerate(COMP):
        for s,sig in enumerate(SIGNALS3):
            for t,threshold in enumerate(THR):
                c=stat[:,j,s,t]
                rows.append(dict(window=window,signal=sig,threshold=threshold,n=len(days),days=len(np.unique(days)),
                    night_did=short(night[:,j,s,t].mean()),day_did=short(day[:,j,s,t].mean()),
                    night_minus_day=short(c[0]),low=short(c[1]),high=short(c[2]),analysis="post_hoc"))
    write_rows("sector_difference.csv",rows)
    print("Night minus day on common events",len(days),len(set(days)),flush=True)


def shared(x,night):
    i,j=np.triu_indices(x.shape[-1],1)
    r1=pearson(np.diff(x,axis=1))
    r2=pearson(x[:,1:])
    both=np.isfinite(r1)&np.isfinite(r2)
    pair_counts=np.empty((len(x),3),np.uint16)
    joint=np.empty((len(x),2,3,3),np.uint16)
    n=np.empty((len(x),3),np.uint8)
    adj=np.zeros((len(x),x.shape[-1],x.shape[-1]),bool)
    for k,mask in enumerate((both,both&night[:,i]&night[:,j],both&~night[:,i]&~night[:,j])):
        adj[:,i,j]=mask
        n[:,k]=(adj.any(1)|adj.any(2)).sum(1)
        pair_counts[:,k]=mask.sum(1)
        for t,th in enumerate(THR):
            joint[:,0,k,t]=(mask&(r1>=th)).sum(1)
            joint[:,1,k,t]=(mask&(r2>=th)).sum(1)
    return pair_counts,joint,n


def common_pairs(pairs,orig_den,orig_stations,orig_links,N,mlt,offset):
    end=(pairs[:,:,None]+LAG)//5
    unique,inv=np.unique(end.ravel(),return_inverse=True)
    ds=np.empty((len(unique),3),np.uint16)
    es=np.empty((len(unique),2,3,3),np.uint16)
    ns=np.empty((len(unique),3),np.uint8)
    for a in range(0,len(unique),BLOCK):
        s=slice(a,a+BLOCK)
        u=unique[s]
        x=N[u[:,None]+np.arange(-13,0)]
        ds[s],es[s],ns[s]=shared(x,groups(u,mlt,offset)[0])
        if a%(500*BLOCK)==0:
            print("common pair block",a,"/",len(unique),flush=True)
    den=ds[inv].reshape(*end.shape,1,3)
    stations=ns[inv].reshape(*end.shape,1,3)
    links=es[inv].reshape(*end.shape,2,3,3)
    check((den<=orig_den).all() and (stations<=orig_stations).all() and (links<=orig_links).all(), "not intersection")
    check(np.all((orig_den!=den)[...,None] | (links==orig_links)), "unexpected links")
    common=groups_for_summary(den,stations)
    original=groups_for_summary(orig_den,orig_stations)
    rows,counts=[],[]
    for region in REGIONS:
        r,use=common[region]
        use &= original[region][1]
        d=den[use,:,:,:,r]
        y=window_did(density(links[use,:,:,:,r,:],d))
        days=pairs[use,0]//1440
        stat=bootstrap(y,days)
        counts.append(dict(region=region,n=len(days),days=len(set(days)),lag_arms=d.size,
                possible_different=int((orig_den[use,:,:,0,r]!=orig_den[use,:,:,1,r]).sum()),
                distinct_masks=int((orig_den[use,:,:,:,r]!=d).any(-1).sum()),
                original_dN_mean_den=short(orig_den[use,:,:,0,r].mean()),
                original_N_mean_den=short(orig_den[use,:,:,1,r].mean()),
                common_min_den=int(d.min()),common_mean_den=short(d.mean()),common_max_den=int(d.max())))
        for j,window in enumerate(COMP):
            for s,sig in enumerate(SIGNALS3):
                for t,th in enumerate(THR):
                    x=stat[:,j,s,t]
                    rows.append(dict(region=region,window=window,signal=sig,threshold=th,n=len(days),days=len(set(days)),
                                     did=short(x[0]),low=short(x[1]),high=short(x[2]),analysis="post_hoc"))
    write_rows("common_pair_counts.csv",counts)
    write_rows("common_pair_effects.csv",rows)
    print(counts)


if __name__=="__main__":
    with np.load(OUT/"counts.npz",allow_pickle=False) as z:
        pairs,den,links,stations=(z[k] for k in ("pairs","den","links","stations"))
    sector(pairs,den,links,stations)
    N,mlt,offset,_=load_data(Path("processed"))
    common_pairs(pairs,den,stations,links,N,mlt,offset)
