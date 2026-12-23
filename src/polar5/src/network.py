"""Single-thread, bounded-block, common-sample Pearson calculations."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import platform
import time
from pathlib import Path
import numpy as np
from catalog import check, digest, match, LAG, OUT, LIMIT, report

THR = np.array([0.6,0.7,0.8])
REGIONS = ("all","night","day")
SIGNALS = ("dN","N")
HOURLY = "630759f6022bf39c92106fdea237db66a608a2585194594e4459f5ee584c4af2"
FIVE = "46fbc3b51ab1cbc9cc5d6f6f5ae796013cebc3772f41ee08f85d9d21d9ecb26c"
BLOCK = 64


def load_data(root):
    hour, five = root/"polar.npz", root/"polar5.npz"
    check(digest(hour)==HOURLY and digest(five)==FIVE, "input hash mismatch")
    with np.load(hour,allow_pickle=False) as h, np.load(five,allow_pickle=False) as f:
        check(np.array_equal(h["code"],f["code"]), "station order")
        np.testing.assert_array_equal(f["time"], np.arange("2006-01-01","2009-01-01",5,dtype="datetime64[m]"))
        return f["N"], f["mlt"], h["mlt_offset_deg"], f["code"]


def pearson(x):
    """x shape [window,12,station]. Return correlation for unordered pairs, NaN if undefined."""
    n = x.shape[-1]
    i,j = np.triu_indices(n,1)
    good = np.isfinite(x)
    m = good.astype(np.float64)
    # Pre-center each column, then adjust means separately on each pair's intersection.
    values = np.where(good,x,0.)
    mean = values.sum(1)/np.maximum(1,m.sum(1))
    x0 = np.where(good, x - mean[:,None,:], 0.)
    mt = m.swapaxes(1,2)
    count = mt @ m
    sums = mt @ x0
    raw_ss = mt @ (x0*x0)
    cross = x0.swapaxes(1,2) @ x0
    safe = np.maximum(count,1.)
    cov = cross - sums*sums.swapaxes(1,2)/safe
    ss = raw_ss - sums*sums/safe
    enough = count[:,i,j] >= 10
    vx,vy = ss[:,j,i],ss[:,i,j]
    ok = enough & (vx>0) & (vy>0)
    r = np.full_like(vx,np.nan)
    np.divide(cov[:,i,j],np.sqrt(np.maximum(vx,0)*np.maximum(vy,0)),out=r,where=ok)
    # Re-evaluate numerically ambiguous variances, including non-constant marginal
    # columns that become constant on their common support.
    ambiguous = enough & (((vx <= 1e-10*raw_ss[:,j,i]) & (raw_ss[:,j,i]>0)) |
                          ((vy <= 1e-10*raw_ss[:,i,j]) & (raw_ss[:,i,j]>0)))
    for a,b in zip(*np.nonzero(ambiguous)):
        shared = good[a,:,i[b]] & good[a,:,j[b]]
        u,v = x[a,shared,i[b]],x[a,shared,j[b]]
        r[a,b] = np.nan if np.ptp(u)==0 or np.ptp(v)==0 else np.corrcoef(u,v)[0,1]
    return np.clip(r,-1.,1.)


def groups(end, mlt, offset):
    # end is exclusive. The last completed slot was labeled at its left edge +2 min.
    actual = mlt[end-1]
    fallback = ((end[:,None]*5-3)%1440/60 + offset[None,:]/15)%24
    used = np.where(np.isfinite(actual),actual,fallback)
    check(np.isfinite(used).all(), "missing static coordinate")
    night = (used>=18) | (used<6)
    return night, ~np.isfinite(actual)


def metrics(x, night):
    n = x.shape[-1]
    i,j = np.triu_indices(n,1)
    r = pearson(x)
    ok = np.isfinite(r)
    den = np.empty((len(x),3),np.uint16)
    edge = np.empty((len(x),3,3),np.uint16)
    stations = np.empty((len(x),3),np.uint8)
    adj = np.zeros((len(x),n,n),bool)
    for k, eligible in enumerate((ok, ok & night[:,i] & night[:,j],
                                  ok & ~night[:,i] & ~night[:,j])):
        den[:,k] = eligible.sum(1)
        for t,th in enumerate(THR):
            edge[:,k,t] = (eligible & (r>=th)).sum(1)
        adj[:,i,j] = eligible
        member = adj.any(1) | adj.any(2)
        stations[:,k] = member.sum(1)
        if k==0:
            network = member.copy()
    return den,edge,stations,network


def compute(pairs, N, mlt, offset):
    end = (pairs[:,:,None]+LAG)//5
    check(end.min()>=13 and end.max()<=len(N), "grid boundary")
    check(np.all((pairs[:,:,None]+LAG-end*5 >= 0) & (pairs[:,:,None]+LAG-end*5 < 5)), "floor")
    post = end[:,:,LAG==70].squeeze(-1)*5-65-pairs
    check(((post>=1)&(post<=5)).all(), "not fully post-onset")
    # Cache repeated end slots. Bounding batch size limits each matrix to 64x68x68.
    unique, inverse = np.unique(end.ravel(),return_inverse=True)
    q, n = len(unique), N.shape[1]
    den = np.empty((q,2,3),np.uint16)
    links = np.empty((q,2,3,3),np.uint16)
    stations = np.empty((q,2,3),np.uint8)
    masks = np.empty((q,6,n),bool)
    for a in range(0,q,BLOCK):
        s = slice(a,a+BLOCK)
        e = unique[s]
        x = N[e[:,None]+np.arange(-13,0)]
        night, fallback = groups(e,mlt,offset)
        masks[s,0] = night
        masks[s,1] = fallback
        for k,v in enumerate((np.diff(x,axis=1),x[:,1:])):
            den[s,k], links[s,k], stations[s,k], masks[s,4+k] = metrics(v,night)
            masks[s,2+k] = np.isfinite(v).sum(1)<10
        if a % (BLOCK*400)==0:
            print("network", a, "/", q, "unique windows",flush=True)
    def expand(z):
        return z[inverse].reshape(*end.shape,*z.shape[1:])
    return dict(den=expand(den), links=expand(links), stations=expand(stations),
                masks=expand(np.packbits(masks,axis=2,bitorder="little"))), q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog",type=Path)
    parser.add_argument("--processed",type=Path,default=Path("processed"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    begin = time.monotonic()
    pairs = match(args.catalog)
    N,mlt,offset,codes = load_data(args.processed)
    res,q = compute(pairs,N,mlt,offset)
    # Numeric aggregate cache stays on the analysis machine.
    np.savez(OUT/"counts.npz", pairs=pairs, codes=codes, **res)
    meta = dict(python=platform.python_version(),numpy=np.__version__,threads=1,block=BLOCK,
                platform=platform.system(),hourly_sha256=HOURLY,five_sha256=FIVE,
                unique_windows=int(q),windows_evaluated=int(len(pairs)*2*len(LAG)),
                elapsed_seconds=round(time.monotonic()-begin,2))
    try:
        import psutil
        peak = psutil.Process().memory_info()
        meta["peak_working_set_bytes"] = int(peak.peak_wset)
    except (ImportError,AttributeError):
        pass
    report("environment.json",meta)
    print(meta,flush=True)


if __name__=="__main__":
    main()
