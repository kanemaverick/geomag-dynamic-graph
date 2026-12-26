"""Regularized logistic head with an optional, fixed within-event ranking loss."""
import numpy as np
from .pairing import require

RIDGE=0.0005
PAIR=0.005
TOL=1.e-8
CHUNK=2048
STEPS=60
BACKTRACKS=32
SLOTS=49
RESPONSE=(*range(25,35),*range(39,43))
COVER=tuple(range(43,49))


class FitFailure(Exception):
    pass


def pseudo_raw(year,t,valid):
    """Draw on the full unfiltered annual clock, then preserve the 14 observation bits."""
    require(valid.shape==(len(t),14) and valid.dtype==bool and len(t)>0 and
            t.dtype.kind in "iu" and (np.diff(t.astype(np.int64))>0).all() and t[0]>=0,
            "pseudo feature clock")
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([42,int(year)])))
    raw=rng.standard_normal((int(t[-1])+1,14))[t]
    return np.where(valid,raw,np.nan)


def fit_pseudo(raw):
    require(raw.ndim==2 and raw.shape[1]==14 and len(raw)>0 and not np.isinf(raw).any(),"pseudo rows")
    count=np.isfinite(raw).sum(0)
    fill=np.array([np.median(x[np.isfinite(x)]) if n else 0. for x,n in zip(raw.T,count)])
    dense=np.where(np.isfinite(raw),raw,fill)
    center=dense.mean(0)
    sd=dense.std(0)
    return dict(n=len(raw),count=count.tolist(),fill=fill.tolist(),
                center=center.tolist(),sd=sd.tolist(),locked=((sd<1e-8)|(count==0)).tolist())


def transform_pseudo(raw,params):
    dense=np.where(np.isfinite(raw),raw,params["fill"])
    z=(dense-params["center"])/np.where(params["locked"],1.,params["sd"])
    z[:,np.asarray(params["locked"])]=0.
    return np.clip(z,-8.,8.)


def design(x,arm,pseudo=None):
    """Keep 49 physical slots. Closed columns are zero after scaling."""
    require(arm in ("paired","point","W","M","N42") and x.ndim==2 and x.shape[1]==SLOTS and
            np.isfinite(x).all() and np.max(np.abs(x),initial=0.)<=8., "visible design")
    if arm in ("paired","point"):
        return x
    a=x.copy()
    if arm=="W":
        a[:,COVER]=0.
    if arm=="N42":
        require(pseudo is not None and pseudo.shape==(len(x),14) and np.isfinite(pseudo).all()
                and np.max(abs(pseudo),initial=0.)<=8.,"pseudo design")
        a[:,RESPONSE]=pseudo
    else:
        a[:,RESPONSE]=0.
    return a


def differences(x,plan):
    # The intercept cancels exactly.
    return x[plan["neg"]]-x[plan["pos"]]


def objective(theta,x,y,dx,pair_weights,with_pair,derivatives=True):
    """Pooled mean binary loss plus a normalized mean pair loss, ridge outside both."""
    b=theta[1:]
    value=RIDGE*(b@b)/2.
    g=RIDGE*theta
    g[0]=0.
    h=RIDGE*np.eye(len(theta))
    h[0,0]=0.
    for i in range(0,len(y),CHUNK):
        xx=x[i:i+CHUNK]
        yy=y[i:i+CHUNK]
        z=xx@b+theta[0]
        value+=np.logaddexp(0.,np.where(yy,-z,z)).sum()/len(y)
        if derivatives:
            prob=np.exp(-np.logaddexp(0.,-z))
            r=(prob-yy)/len(y)
            w=prob*(1.-prob)/len(y)
            g[0]+=r.sum()
            g[1:]+=xx.T@r
            h[0,0]+=w.sum()
            cross=xx.T@w
            h[0,1:]+=cross
            h[1:,0]+=cross
            h[1:,1:]+=(xx.T*w)@xx
    if with_pair:
        z=dx@b
        w=PAIR*pair_weights
        value+=w@np.logaddexp(0.,z)
        if derivatives:
            p=np.exp(-np.logaddexp(0.,-z))
            g[1:]+=dx.T@(p*w)
            h[1:,1:]+=(dx.T*(p*(1.-p)*w))@dx
    return float(value),g,h


def fit(x,plan,*,with_pair):
    y=plan["y"]
    require(y.dtype==bool and x.shape==(len(y),SLOTS) and np.isfinite(x).all(),"training design")
    if not 0<y.sum()<len(y):
        raise FitFailure("missing binary class")
    if with_pair and not plan["n_paired"]:
        raise FitFailure("no valid within-event pairs")
    dx=differences(x,plan)
    if len(dx):
        require((~y[plan["neg"]]).all() and y[plan["pos"]].all() and
                np.isclose(plan["weight"].sum(),1.,rtol=0.,atol=1.e-12),"invalid training pair")
    args=(x,y,dx,plan["weight"],with_pair)
    theta=np.zeros(SLOTS+1)
    theta[0]=np.log(y.sum()/(len(y)-y.sum()))
    for step in range(STEPS+1):
        loss,g,h=objective(theta,*args)
        error=float(abs(g).max())
        if not np.isfinite(loss+error):
            raise FitFailure("nonfinite objective")
        if error<=TOL:
            return dict(beta=theta.tolist(),paired=bool(with_pair),n=len(y),n_pos=int(y.sum()),
                        n_paired=int(plan["n_paired"]),steps=step,loss=loss,max_grad=error)
        if step==STEPS:
            break
        try:
            direction=np.linalg.solve(h,g)
        except np.linalg.LinAlgError as e:
            raise FitFailure("singular Hessian") from e
        for back in range(BACKTRACKS):
            rate=0.5**back
            candidate=theta-rate*direction
            trial=objective(candidate,*args,derivatives=False)[0]
            if trial<=loss-1.e-4*rate*(g@direction)+1.e-14:
                theta=candidate
                break
        else:
            raise FitFailure("line search")
    raise FitFailure("iteration limit")


def positive_rank(z):
    """Strictly increasing, bounded scores. No probability interpretation."""
    z=np.asarray(z,dtype=float)
    require(z.ndim==1 and np.isfinite(z).all() and len(z)>0,"nonfinite logits")
    s=.5+np.arctan(z/8.)/np.pi
    distinct,index=np.unique(z,return_index=True)
    require((s>0.).all() and (s<1.).all() and (np.diff(s[index])>0.).all(),
            "saturation or new tie after mapping")
    return s,dict(n=len(s),unique=len(distinct),ties=len(s)-len(distinct),saturated=0,new_ties=0)


def score(x,model):
    theta=np.asarray(model["beta"],dtype=float)
    require(x.ndim==2 and x.shape[1]==SLOTS and theta.shape==(SLOTS+1,),"model shape")
    return positive_rank(x@theta[1:]+theta[0])
