#!/usr/bin/env python3
"""固定 UTC 日历块配对自举。只读预测明细，默认输出 CSV 到标准输出。"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SEED = 20261223
B = 5000
MODELS = ["gnn_dynamic_obs", "gnn_identity", "gnn_static_geo", "gnn_dynamic_perm", "nograph_station_gru"]
GRID = pd.date_range("2023-01-01", "2025-01-01", freq="h", inclusive="left", tz="UTC")
PRED = "model/final_test/predictions_test.csv.gz"


def need(test, why):
    if not test:
        raise ValueError(why)


def errors(root):
    # 先对逐时预测做三种子等权平均。所有模型、种子都必须落在相同的整点。
    idx = GRID[59:-3]
    cols = ["time_utc","model","seed","obs_t","obs_h1","obs_h2","obs_h3",
            "pred_h1","pred_h2","pred_h3"]
    tab = pd.read_csv(root/PRED, usecols=cols, dtype={"model":"category","time_utc":"category"})
    pred = np.zeros((len(GRID),len(MODELS),3))
    obs = None
    for m,name in enumerate(MODELS):
        data = tab.loc[tab.model==name]
        need(set(data.seed)=={42,123,456}, name+" 种子")
        for seed,g in data.groupby("seed"):
            g = g.sort_values("time_utc")
            need(pd.DatetimeIndex(pd.to_datetime(g.time_utc,utc=True)).equals(idx),name+" 时间")
            truth = g[["obs_t","obs_h1","obs_h2","obs_h3"]].to_numpy(float)
            if obs is None:
                obs = truth
                need(np.array_equal(obs[:-1,1:],obs[1:,:-1]), "连续标签")
            need(np.array_equal(truth,obs),name+" 标签")
            pred[59:-3,m] += g[["pred_h1","pred_h2","pred_h3"]].to_numpy(float)/3
    need(np.isfinite(pred).all() and np.isfinite(obs).all(),"非有限值")
    squared = np.zeros_like(pred)
    squared[59:-3] = (pred[59:-3]-obs[:,None,1:])**2
    available = np.zeros(len(GRID),dtype=bool)
    available[59:-3] = True
    return squared,available


def evaluate(sq, valid):
    # 每个块只在日历网格上定义一次。先抽块号，再对同一组块分别做全样本和屏蔽后汇总。
    may = (GRID>=pd.Timestamp("2024-05-09",tz="UTC")) & (GRID<pd.Timestamp("2024-05-15",tz="UTC"))
    exclude = np.convolve(may.astype(int),np.ones(4,dtype=int),"full")[3:]>0
    need((valid & exclude).sum()==147,"剔除行数")
    for days in (7,14):
        starts = np.arange(0,len(GRID),days*24)
        k = len(starts)
        draws = np.random.default_rng(SEED).integers(k,size=(B,k))
        weights = np.zeros((B,k),dtype=int)
        np.add.at(weights,(np.arange(B)[:,None],draws),1)
        for subset,mask in [("full",valid),("exclude_may09_14",valid & ~exclude)]:
            n = np.add.reduceat(mask.astype(int),starts)
            sse = np.add.reduceat(sq*mask[:,None,None],starts,axis=0)
            need(n.sum()==mask.sum() and (n>0).all(),"块覆盖")
            est = np.sqrt(sse.sum(0)/n.sum()).mean(axis=1)
            np.testing.assert_allclose(est,np.sqrt(sq[mask].mean(0)).mean(1),rtol=1e-12)
            den = weights @ n
            sums = np.einsum("bk,kmh->bmh",weights,sse)
            sampled = np.sqrt(sums/den[:,None,None]).mean(2)
            # 直接展开第一个抽样，验证短块、重复块和缺口处理
            rows = np.concatenate([np.arange(starts[j],min(starts[j]+24*days,len(GRID)))
                                   for j in draws[0]])
            np.testing.assert_allclose(sampled[0],np.sqrt(sq[rows[mask[rows]]].mean(0)).mean(1),rtol=1e-12)
            for j,m in enumerate(MODELS[1:],1):
                d = sampled[:,0]-sampled[:,j]
                low,high = np.quantile(d,[.025,.975])
                yield dict(sample=subset,block_days=days,n_blocks=k,n=int(n.sum()),
                           first_block_n=int(n[0]),last_block_n=int(n[-1]),removed=int(valid.sum()-n.sum()),
                           seed=SEED,B=B,model=MODELS[0],reference=m,
                           rmse_dynamic_nT=est[0],rmse_reference_nT=est[j],
                           delta_nT=est[0]-est[j],ci95_lo_nT=low,ci95_hi_nT=high)


def compute(root):
    return pd.DataFrame(evaluate(*errors(root)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--verify",type=Path,help="重算并比对给定 CSV，不写文件")
    args = parser.parse_args()
    result = compute(args.root)
    if args.verify:
        pd.testing.assert_frame_equal(result,pd.read_csv(args.verify),atol=2e-9,rtol=0)
        print(f"PASS {len(result)} 个日历块配对区间，B={B}，seed={SEED} ← {PRED}")
    else:
        result.to_csv(sys.stdout,index=False,float_format="%.10f")
