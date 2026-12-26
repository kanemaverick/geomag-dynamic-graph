"""Pure NumPy. No clock-name input to the availability switch or the predictor."""
import numpy as np

RIDGE = 10.
CHUNK = 2048
TOL = 1.e-6
STEPS = 60
WEIGHTS = (.5,.5)


def require(cond, message):
    if not cond:
        raise ValueError(message)


def available_counts(valid, selected, latest):
    """Three raw counts before response aggregation. latest is a UTC hour index."""
    valid, selected, latest = map(np.asarray, (valid,selected,latest))
    require(valid.ndim==2 and selected.shape==(valid.shape[1],) and
            valid.dtype==selected.dtype==bool and latest.ndim==1 and
            latest.dtype.kind in "iu" and (latest>=2).all() and (latest<len(valid)).all(),
            "need observed station bits, frozen selection and valid hour indices")
    at = latest.astype(np.int64)[:,None]-np.array([2,1,0])
    count = valid[:,selected].sum(axis=1)
    return count[at]


def no_station(counts):
    counts = np.asarray(counts)
    require(counts.ndim==2 and counts.shape[1]==3 and counts.dtype.kind in "iu"
            and (counts>=0).all(), "three nonnegative integer station counts required")
    return (counts==0).all(axis=1)


def probability(logit):
    require(np.isfinite(logit).all(),"nonfinite logit")
    return np.exp(-np.logaddexp(0.,-logit))


def switch(offset, addition, counts):
    """Return baseline, augmented and guarded scores. Drop the entire added logit."""
    missing = no_station(counts)
    offset, addition = np.asarray(offset), np.asarray(addition)
    require(offset.shape==addition.shape==missing.shape, "unaligned logits")
    base = probability(offset)
    plain = probability(offset+addition)
    protected = probability(offset+np.where(missing,0.,addition))
    require(np.array_equal(protected[missing],base[missing]) and
            np.array_equal(protected[~missing],plain[~missing]),"switch invariant")
    return base, plain, protected


def inputs(view, kind, rows=slice(None)):
    """The offset uses 7 visible drivers. Each augmentation has 13 slots and a bias."""
    if kind=="wind":
        w = view["w"][rows]
        return np.column_stack((np.ones(len(w)),w))
    require(kind in ("station","coverage","noise"),"unknown addition")
    cov = view["m"][rows]
    missing = view["counts"][rows]==0
    if kind=="coverage":
        response = np.zeros((len(cov),4))
    else:
        response = view["s" if kind=="station" else "noise"][rows]*view["q"][rows]
    return np.column_stack((np.ones(len(cov)),cov,missing,response))


class FitFailure(Exception):
    pass


def validate(blocks):
    n, pos = 0, 0
    for block in blocks:
        rows, y = block["rows"], block["y"]
        require(rows.ndim==1 and y.shape==rows.shape and y.dtype==bool and rows.dtype.kind in "iu"
                and (rows>=0).all() and (np.diff(rows.astype(np.int64))>0).all(),"training rows")
        first, second = block["views"]
        length=len(first["w"])
        require((rows<length).all() and np.array_equal(first["w"],second["w"]), "driver drift")
        for view in (first,second):
            for key,width in (("w",7),("m",6),("s",4),("noise",4),("q",1),("counts",3)):
                require(view[key].shape==(length,width) and np.isfinite(view[key]).all(),
                        "invalid "+key)
            miss = no_station(view["counts"])
            require((view["q"]>=0).all() and (view["q"]<=1).all() and not view["q"][miss].any()
                    and not view["s"][miss].any() and not view["noise"][miss].any(),
                    "station data retained when unavailable")
        n += len(y)
        pos += int(y.sum())
    if not 0<pos<n:
        raise FitFailure("missing class")
    return n,pos


def batches(blocks, kind, offsets):
    for i, block in enumerate(blocks):
        for start in range(0,len(block["rows"]),CHUNK):
            ix=slice(start,start+CHUNK)
            rows, y=block["rows"][ix],block["y"][ix]
            for j,weight in enumerate((1.,) if kind=="wind" else WEIGHTS):
                x=inputs(block["views"][j],kind,rows)
                yield x,y,weight,offsets[i][ix]


def objective(theta, blocks, kind, offsets, derivatives=True):
    """Sum loss over issue hours. Repeated views split a single hour's weight."""
    cost = .5*RIDGE*(theta[1:]@theta[1:])
    g = theta*RIDGE
    g[0] = 0.
    h = np.eye(len(theta))*RIDGE
    h[0,0] = 0.
    for x,y,weight,offset in batches(blocks,kind,offsets):
        z = offset + x@theta
        cost += weight*np.logaddexp(0.,np.where(y,-z,z)).sum()
        if derivatives:
            p = probability(z)
            g += weight*(x.T@(p-y))
            h += weight*((x.T*(p*(1.-p)))@x)
    return float(cost),g,h


def optimize(blocks,kind,offsets):
    n,pos=validate(blocks)
    theta=np.zeros(8 if kind=="wind" else 14)
    if kind=="wind":
        theta[0]=np.log(pos/(n-pos))
    for step in range(STEPS+1):
        loss,g,h=objective(theta,blocks,kind,offsets)
        err=float(np.max(abs(g)))
        if not np.isfinite(loss+err):
            raise FitFailure("nonfinite objective")
        if err<=TOL:
            return dict(beta=theta.tolist(),kind=kind,n=n,n_pos=pos,steps=step,
                        objective=loss,max_abs_gradient=err)
        if step==STEPS:
            break
        try:
            direction=np.linalg.solve(h,g)
        except np.linalg.LinAlgError as error:
            raise FitFailure("singular Hessian") from error
        for halve in range(30):
            rate=.5**halve
            trial=theta-rate*direction
            candidate=objective(trial,blocks,kind,offsets,False)[0]
            if candidate<=loss-1.e-4*rate*(g@direction)+1.e-12:
                theta=trial
                break
        else:
            raise FitFailure("line search")
    raise FitFailure("iteration limit")


def fit_wind(blocks):
    return optimize(blocks,"wind",[np.zeros(len(b["rows"])) for b in blocks])


def fit_addition(blocks,wind,kind):
    """A fixed offset on the same fit rows, never an out-of-sample prediction."""
    require(kind in ("coverage","noise","station") and wind["kind"]=="wind", "fit order")
    offsets=[inputs(b["views"][0],"wind",b["rows"])@np.asarray(wind["beta"]) for b in blocks]
    return optimize(blocks,kind,offsets)


def predict(view,wind,additions):
    """Only real station augmentation yields the paired plain/guard scores."""
    offset=inputs(view,"wind")@np.asarray(wind["beta"])
    out=dict(wind=probability(offset))
    for kind,model in additions.items():
        require(kind==model["kind"] and kind in ("station","noise","coverage"), "invalid component")
        delta=inputs(view,kind)@np.asarray(model["beta"])
        _,plain,guard=switch(offset,delta,view["counts"])
        if kind=="station":
            out.update(plain=plain,guard=guard)
        else:
            out[kind]=guard
    return out


def cooldown(t,eligible,p,c):
    """The returned next hour is the first hour free of cooldown, ignoring eligibility."""
    t,eligible,p = map(np.asarray,(t,eligible,p))
    require(t.ndim==1 and len(t)>0 and t.shape==eligible.shape==p.shape and t.dtype.kind in "iu"
            and (np.diff(t.astype(np.int64))==1).all() and eligible.dtype==bool and
            np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and c>0., "invalid clock or score")
    raw=eligible & (p>0.) & (p>=c)
    fired=np.zeros(len(t),bool)
    free=np.empty(len(t),bool)
    next_hour=np.empty(len(t),np.int64)
    allowed=int(t[0])
    for i,h in enumerate(t.tolist()):
        free[i]=h>=allowed
        if raw[i] and free[i]:
            fired[i]=True
            allowed=h+3
        next_hour[i]=max(h+1,allowed)
    return dict(raw=raw,fired=fired,free=free,next_hour=next_hour)
