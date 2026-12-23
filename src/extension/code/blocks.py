"""Paired moving-block bootstrap on real consecutive issue indices, independent of compacted row order."""
import numpy as np

HORIZONS=("h1","h2","h3","mean3")
B=2000
L=48
SEED=20261223


def layout(times, n_boot=B, length=L, seed=SEED):
    t=times.astype("datetime64[h]")
    assert len(t) and (np.diff(t).astype(int)>0).all()
    boundaries=(np.diff(t).astype(int)!=1)|(np.diff(t.astype("datetime64[Y]").astype(int))!=0)
    segments=np.split(np.arange(len(t)),np.flatnonzero(boundaries)+1)
    rng=np.random.default_rng(seed)
    plan=[]
    meta=[]
    for ix in segments:
        n=len(ix)
        k,r=divmod(n,length)
        if k:
            starts=rng.integers(ix[0],ix[-1]-length+2,size=(n_boot,k))
            assert (t[starts+length-1]-t[starts]==np.timedelta64(length-1,"h")).all()
            plan.append((starts,length))
        if r:
            # The remaining r rows come from a uniformly drawn consecutive sub-block.
            extra=rng.integers(ix[0],ix[-1]-r+2,size=(n_boot,1))
            assert (t[extra+r-1]-t[extra]==np.timedelta64(r-1,"h")).all()
            plan.append((extra,r))
        meta.append(dict(first_start_utc=str(t[ix[0]]),last_start_utc=str(t[ix[-1]]),n=n,
            n_complete_blocks=k,remainder_h=r,n_available_starts=max(n-length+1,0)))
    assert sum(a.shape[1]*b for a,b in plan)==len(t)
    return plan,meta


def resampled_rmse(err,plan):
    sq=err.astype("f8")**2
    csum=np.vstack([np.zeros((1,3)),np.cumsum(sq,axis=0)])
    sse=np.zeros((plan[0][0].shape[0],3))
    for starts,l in plan:
        sse+=(csum[starts+l]-csum[starts]).sum(1)
    b=np.sqrt(sse/len(sq))
    pt=np.sqrt(sq.mean(0))
    return np.r_[pt,pt.mean()],np.column_stack([b,b.mean(1)])


def contrast(a,b,**labels):
    delta=a[0]-b[0]
    d=a[1]-b[1]
    lo,hi=np.percentile(d,[2.5,97.5],axis=0)
    return [dict(**labels,horizon=h,rmse_a=a[0][j],rmse_b=b[0][j],delta_nT=delta[j],
                 lo95=lo[j],hi95=hi[j],repeats=len(d),block_hours=L,resampling_seed=SEED)
            for j,h in enumerate(HORIZONS)]
