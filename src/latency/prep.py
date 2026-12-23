"""WDC independent latency replay."""
import math
DIPOLE_POLE_LAT_DEG = 80.65
DIPOLE_POLE_LON_DEG = -72.68
import hashlib
import json
from pathlib import Path
from typing import Tuple
from types import SimpleNamespace
import numpy as np
import pandas as pd
from src.config import ExperimentConfig
from src.dataset import build_static_geo_base

CFG=ExperimentConfig()
SEEDS=CFG.test_seeds
STATIC=("codes","mlat","mlon","lat","lon")
GLOBAL=("index","bz","speed","density","pressure")
SCALE={"dst":1.}
BLIND=False
DATA=Path("../data/hourly_qc.npz")
OUT=Path("outputs")
CKPT=OUT/"weights"
DATASHA="495486a4c548f1b5881b793fb3b936ff25e82c915d1c1ddd1bb22d6417e23c89"
PLANSHA="312191b74e09cbc1c74e012d2acdfef4d4f9d2f97b408df3f87766fe973ad18c"
START=np.datetime64("2012-01-01T00","h")
V,T,END=87672,96432,113976


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".partial")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)


def read(target,lo,hi,path=DATA):
    # Select fields explicitly. No other index, AU or AL.
    assert target in SCALE and sha(path)==DATASHA
    with np.load(path,allow_pickle=False) as z:
        t=z["time"]
        assert np.array_equal(t,START+np.arange(END)) and t.dtype=="datetime64[h]"
        assert t[V]==np.datetime64(CFG.val_start) and t[T]==np.datetime64(CFG.test_start)
        raw={k:z[k] for k in STATIC}

        assert len(set(raw["codes"]))==68
        raw["time"]=t[lo:hi]
        for k in ("B","dst",*GLOBAL[1:]):
            raw[k]=z[k][lo:hi].copy()
    return arrange(raw,lo)


def arrange(raw,lo):
    y=raw["dst"]
    if BLIND:
        raw["index"]=np.zeros_like(y)
    else:
        raw["index"]=np.r_[np.nan,y[:-1]]
        for cut in (V,T):
            if lo<cut<lo+len(y):
                raw["index"][cut-lo]=np.nan
    return raw


def compute_subsolar_mlon_deg(times_h: np.ndarray) -> np.ndarray:
    """Compute subsolar geomagnetic longitude (degrees in [-180, 180)) for UTC datetime64[h]."""
    ts = pd.to_datetime(times_h)
    # Day of year (1..366) and UTC hour at interval center (t + 0.5h) or start (t)
    # Timestamp marks interval start; at hour end t, we use interval midpoint t+0.5h for physical solar position.
    doy = ts.day_of_year.to_numpy(dtype=np.float64)
    ut_hour = ts.hour.to_numpy(dtype=np.float64) + 0.5

    # Approximate solar declination (radians)
    gamma = 2.0 * np.pi * (doy - 1.0 + (ut_hour - 12.0) / 24.0) / 365.25
    decl_rad = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
    )
    # Subsolar geographic longitude (radians)
    lon_sun_rad = np.deg2rad((12.0 - ut_hour) * 15.0)

    # Unit vector of subsolar point in geographic Cartesian frame
    cos_d = np.cos(decl_rad)
    sx = cos_d * np.cos(lon_sun_rad)
    sy = cos_d * np.sin(lon_sun_rad)
    sz = np.sin(decl_rad)

    # Rotate into centered dipole geomagnetic coordinates
    lat_p = math.radians(DIPOLE_POLE_LAT_DEG)
    lon_p = math.radians(DIPOLE_POLE_LON_DEG)
    sin_lp, cos_lp = math.sin(lat_p), math.cos(lat_p)
    sin_ln, cos_ln = math.sin(lon_p), math.cos(lon_p)

    # Standard geographic -> centered-dipole rotation
    # x_m points toward prime geomagnetic meridian, y_m 90 deg east, z_m toward dipole north pole
    x_m = sin_lp * cos_ln * sx + sin_lp * sin_ln * sy - cos_lp * sz
    y_m = -sin_ln * sx + cos_ln * sy
    mlon_sun_deg = np.rad2deg(np.arctan2(y_m, x_m))
    return mlon_sun_deg.astype(np.float32)


def compute_mlt_sin_cos(times_h: np.ndarray, mlon_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return sin(MLT), cos(MLT) arrays of shape (T, N) in float32."""
    mlon_sun = compute_subsolar_mlon_deg(times_h)  # (T,)
    # MLT in hours: 12 + (mlon - mlon_sun) / 15
    angle_rad = np.deg2rad(180.0 + (mlon_deg[None, :] - mlon_sun[:, None]))
    return np.sin(angle_rad).astype(np.float32), np.cos(angle_rad).astype(np.float32)


def segment(raw,lo,hi):
    return {k:v if k in STATIC else v[lo:hi] for k,v in raw.items()}


def channel(raw, i):
    b = raw["B"]
    x = b[:,:,i].astype(np.float64, copy=False) if i < 3 else np.sqrt(b[:,:,0]**2 + b[:,:,1]**2)
    d = np.diff(x, axis=0, prepend=np.nan).astype(np.float32)
    med = pd.DataFrame(x).rolling(48, min_periods=6).median().to_numpy()
    return (x-med).astype(np.float32), d


def globals_raw(raw):
    index,bz,v,n,p = [raw[k].astype(np.float32) for k in GLOBAL]
    bs = np.maximum(0., -bz)
    return [index,np.diff(index,prepend=np.float32(np.nan)),bz,v,n,p,bs,v*bs*1e-3,np.sqrt(np.maximum(0.,p))]


def stats(x):
    finite = x[np.isfinite(x)]
    if not len(finite):
        return [0.,1.]
    s = float(finite.std())
    return [float(finite.mean()), s if s > 1e-6 else 1.]


def fit_stats(train):
    node = [None] * 8
    for i,(a,d) in enumerate(((0,3),(1,4),(2,5),(6,7))):
        anom, diff = channel(train, i)
        node[a],node[d] = stats(anom),stats(diff)
        del anom,diff
    return {"node":node,"global":[stats(x) for x in globals_raw(train)]}


def features(raw, norm):
    def z(x, ms):
        return np.where(np.isfinite(x),np.clip((x-ms[0])/ms[1],-25.,25.),0.).astype(np.float32)
    node = [None]*8
    for i,(a,d) in enumerate(((0,3),(1,4),(2,5),(6,7))):
        anom, diff = channel(raw, i)
        node[a],node[d] = z(anom,norm["node"][a]),z(diff,norm["node"][d])
    valid = np.isfinite(raw["B"]).all(axis=2).astype(np.float32)
    mlat = np.broadcast_to(raw["mlat"].astype(np.float32)[None,:]/90., valid.shape)
    node += [valid,mlat,*compute_mlt_sin_cos(raw["time"],raw["mlon"].astype(np.float32))]
    glob = [z(x,ms) for x,ms in zip(globals_raw(raw), norm["global"])]
    glob += [np.isfinite(raw[k]).astype(np.float32) for k in GLOBAL]
    if BLIND:
        for k in [0,1,9]:
            glob[k]=np.zeros(len(raw["time"]),dtype="f4")
    return np.stack(node,-1), np.stack(glob,-1), diff


def indices(x,lo,hi,labels=True):
    ii=np.arange(lo+59,hi-3)
    return ii if BLIND else ii[np.isfinite(x[ii])]


def build(raw,norm,scale,split,origin=0):
    n=len(raw["time"])
    a=np.empty((n,68,12),np.float32)
    g=np.empty((n,14),np.float32)
    d=np.empty((n,68),np.float32)
    # Reinitialise differences and rolling medians at every split.
    splits={}
    for name,(lo,hi) in split.items():
        splits[name]=indices(raw["index"],lo,hi)
        assert len(splits[name])>0 and splits[name][0]-59>=lo and splits[name][-1]+3<hi
        for i in range(lo,hi,2400):
            begin=max(i-59,lo)
            end=min(i+2400,hi)
            block=features(segment(raw,begin,end),norm)
            for output,x in zip([a,g,d],block):
                output[i:end]=x[i-begin:]
            del block
    assert np.isfinite(g).all() and np.isfinite(a).all()
    return SimpleNamespace(time=raw["time"],node_features=a,global_features=g,dh_series=d,
        static_geo_adj=build_static_geo_base(raw["lat"].astype("f4"),raw["lon"].astype("f4"),CFG.geo_length_scale_km),
        labels=((raw["dst"]-norm["center"])/scale).astype("f4"),split_indices=splits,index=(raw["index"]/scale).astype("f4"),origin=origin)


def guard_features(raw,norm,data,t):
    # Modify every time-varying input after t, not the observed history or frozen parameters.
    probe={k:v.copy() for k,v in segment(raw,t-59,t+4).items()}
    after=slice(60,None)
    for k in ("B",*GLOBAL):
        probe[k][after]=np.nan_to_num(probe[k][after])+12345.
    for x,y in zip(features(probe,norm),[data.node_features,data.global_features,data.dh_series]):
        np.testing.assert_array_equal(x[48:60],y[t-11:t+1])


def path_for(target,model,seed):
    return CKPT/f"{target}_{model}_{seed}.npz"
