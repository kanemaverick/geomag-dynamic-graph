#!/usr/bin/env python3
"""只读核验归档的派生表。无需网络、训练框架或模块源码。"""
import argparse
import calendar
import hashlib
import json
import platform
import struct
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P, S, M = "physics/", "substorm/results/", "model/final_test/"
L = P + "station_influence/"
A = "model/autoresearch/loop-261223-0054/"
GRID = pd.date_range("2012", "2025", freq="h", inclusive="left", tz="UTC")
SPLITS = {"train_2012_2021": (2012, 2022), "val_2022": (2022, 2023),
          "test_2023_2024": (2023, 2025)}
SOURCES = set()


def path(name):
    SOURCES.add(name)
    return ROOT / name


def csv(name, **kwargs):
    return pd.read_csv(path(name), **kwargs)


def js(name):
    return json.loads(path(name).read_text(encoding="utf-8"))


def require(test, why):
    if not test:
        raise ValueError(why)


def same(actual, target, tol=0, what="数值"):
    a, b = np.asarray(actual), np.asarray(target)
    if a.shape != b.shape:
        raise ValueError(f"{what} shape {a.shape} != {b.shape}")
    ok = np.isclose(a, b, rtol=0, atol=tol) if a.dtype.kind in "uif" else a == b
    if not np.all(ok):
        i = tuple(np.argwhere(~ok)[0])
        raise ValueError(f"{what}{i} {a[i]} != {b[i]} (atol={tol})")


def pos(date):
    return GRID.get_loc(pd.Timestamp(str(date), tz="UTC"))


def hours(series):
    return GRID.get_indexer(pd.to_datetime(series, utc=True))


def grid(table, lo, hi):
    ix = np.arange(pos(lo), len(GRID) if hi == 2025 else pos(hi))
    same(table.t_idx, ix, what="连续原始索引")
    same(hours(table.time_start_utc), ix, what="小时起点 UTC")
    end = pd.to_datetime(table.time_end_utc, utc=True)
    require((end == GRID[ix] + pd.Timedelta(hours=1)).all(), "小时末对齐")
    return ix


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def coverage():
    year = csv("data/yearly_coverage_qc.csv").set_index("code").drop("MEAN_ALL_68")
    st = csv("data/station_summary_qc.csv").set_index("code").loc[year.index]
    require(len(year) == year.index.nunique() == 68 and
            not set(year.index).intersection({"KAK", "HON", "HER", "SJG"}), "台站集合")
    same(sorted(year.index), sorted(js("data/selected_stations.json")["codes"]))
    rep = js("data/hourly_qc_report.json")["summary"]
    same(year.qc_masked_hours.sum(), rep["total_masked_station_hours"])
    qc_hash = js("data/hourly_qc_report.json")["output_sha256"]
    for fn in [P+"manifest.json", L+"manifest.json"]:
        same(js(fn)["dataset"]["sha256"],qc_hash)
    same(js("risk/input_hashes.json")["hourly_qc_npz"]["sha256"],qc_hash)
    missing = js(M + "missingness_audit.json")
    info = []
    for name, (lo, hi) in SPLITS.items():
        days = np.array([365 + calendar.isleap(i) for i in range(lo, hi)])
        ratios = year[list(map(str, range(lo, hi)))].to_numpy()
        require(((ratios >= 0) & (ratios <= 1)).all(), "年覆盖率范围")
        weighted = np.average(ratios, axis=1, weights=days)
        same(weighted, year[name], 1.001e-4, name)
        same(year[name], st[name.replace("_", "_cov_", 1)])
        same(weighted.mean(), rep["post_qc_coverage"][name], 1e-4)
        same(weighted.mean(), missing[name]["b_finite_pct"]/100, 5.01e-5)
        same(int(days.sum()*24), missing[name]["n_hours"])
        info.append(f"{lo} {days.sum()*24}h≈{weighted.mean():.3%}")
    return ", ".join(info) + f", QC mask={year.qc_masked_hours.sum()}"


def topology():
    cols = ["t_idx", "time_start_utc", "time_end_utc", "dst", "bz", "pressure", "speed",
            "raw_t70_n_edges", "raw_t70_n_possible_edges", "raw_t70_edge_density",
            "raw_t70_n_edges_hl", "raw_t70_n_possible_hl", "raw_t70_cross_lat_norm_density"]
    tab = csv(P+"hourly_topology_2020_2024.csv.gz", usecols=cols)
    ix = grid(tab, 2020, 2025)
    tab = tab.set_index("t_idx").reindex(np.arange(len(GRID)))
    require(np.isfinite(tab.dst[ix]).all(), "Dst 缺测")
    for suffix, key in [("", "edge_density"), ("_hl", "cross_lat_norm_density")]:
        den = "raw_t70_n_possible_" + ("hl" if suffix else "edges")
        x = tab["raw_t70_n_edges"+suffix] / tab[den]
        same(x[ix], tab["raw_t70_"+key][ix], 1e-12, key)
        tab[key] = x
    return tab


def eligible(dst, threshold):
    # 只在含当前小时的完整 24 h 全部高于阈值时为真
    return pd.Series(dst).rolling(24, min_periods=24).min().to_numpy() > threshold


def crossings(dst, threshold, lo=2023, hi=2025):
    ids = np.flatnonzero((dst[1:] <= threshold) & eligible(dst, threshold)[:-1])+1
    return ids[(GRID[ids].year >= lo) & (GRID[ids].year < hi)]


def delta(values, indices):
    def mean(a, b):
        return values[indices[:, None] + np.arange(a, b+1)].mean(axis=1)
    return mean(-3, -1) - mean(-24, -15)


def physics(t):
    dst = t.dst.to_numpy()
    results = []
    for th in (-100, -50):
        events = crossings(dst, th)
        ev = csv(P+f"events_dst{-th}.csv")
        same(events, ev.t_idx, what="越线")
        same(hours(ev.time_start_utc), events)
        same(dst[events], ev.dst_0)
        keep = []
        for i in events:
            if not keep or i-keep[-1] >= 48:
                keep.append(i)
        same(keep, ev.loc[ev.is_nonoverlap_48h, "t_idx"])
        results.append(f"{th}nT {len(events)}→{len(keep)}")
    pre = np.array(keep)
    results.append(f"−1h≤−30 {(dst[events-1]<=-30).sum()}/{len(events)}")
    stats = csv(P+"summary_statistics.csv").set_index(["analysis_label", "metric"])
    did = {}
    for label, tag, suffix in [("quiet", "", ""), ("at_risk", "at_risk_", "_vs_at_risk")]:
        c = csv(P+"controls_"+tag+"dst50_nonoverlap.csv").sort_values("event_id")
        a = c.control_t_idx.to_numpy()
        same(c.event_id, ev.loc[ev.is_nonoverlap_48h, "event_id"])
        same(pre, c.event_t_idx)
        same(pre, hours(c.event_time_start_utc))
        same(a, hours(c.control_time_start_utc))
        same(a+1, hours(c.control_time_end_utc))
        quiet = label == "quiet"
        require(c.matched.all() and np.diff(np.sort(a)).min() >= (48 if quiet else 24)
                and np.abs(a[:, None]-events).min() >= (72 if quiet else 48), label+"间隔")
        require((a.min() >= pos(2023)+36) and a.max()+24 < len(dst), label+"边界")
        n_same = int((a%24 == pre%24).sum())
        if quiet:
            dd = np.abs(GRID[pre].dayofyear - GRID[a].dayofyear)
            same(np.minimum(dd, 366-dd), c.delta_doy)
            require(n_same == len(a) and max(c.delta_doy)<=45, "同 UTC 同季")
            seg = dst[a[:, None] + np.arange(-36, 25)]
            tier = np.where((seg.min(1)>-20)&(abs(seg).max(1)<40), 1,
                            np.where((seg.min(1)>-30)&(abs(seg).max(1)<50), 2, -1))
            same(tier, c.quiet_tier)
            require(min(tier)>0, "quiet")
        else:
            require((dst[a[:, None]+np.arange(-24,13)] > -50).all(), "at-risk 前后 Dst")
            same(dst[a-1], c.control_dst_m1)
            same(dst[pre-1], c.event_dst_m1)
        for key, var in [("rho", "edge_density"), ("rho_hl","cross_lat_norm_density")]:
            v = t[var].to_numpy()
            d = delta(v,pre)-delta(v,a)
            row = stats.loc[("dst50_nonoverlap"+suffix, "raw_t70_"+var)]
            same(len(d), row.n_valid_did)
            same(d.mean(), row.did_mean, 1e-12, label+" "+key)
            if key=="rho":
                # 边密度是归档分析第 12 个指标，事件按 event_id 升序
                base_seed = 20261223 + (0 if quiet else 3500) + 11*10
                means = np.random.default_rng(base_seed+3).choice(d, size=(10000,len(d))).mean(1)
                bounds = np.quantile(means,[.025,.975])
                signs = np.random.default_rng(base_seed+6).choice([-1.,1.],size=(10000,len(d)))
                pval = (1+(abs((signs*d).mean(1))>=abs(d.mean())-1e-15).sum())/10001
                same([*bounds,pval],[row.did_ci95_lo,row.did_ci95_hi,row.did_perm_p],1e-10)
            did[label,key] = pd.Series(d, index=c.event_id)
        results.append(f"{label} 同UTC {n_same}/{len(a)} DiD={did[label,'rho'].mean():+.7f} [{bounds[0]:+.6f},{bounds[1]:+.6f}] p={pval:.5g}")
    may = csv(P+"may2024_hourly.csv", usecols=["dst","t_idx","time_start_utc"])
    same(dst[may.t_idx], may.dst)
    same(hours(may.time_start_utc), may.t_idx)
    month = t.dst.iloc[pos("2024-05"):pos("2024-06")]
    same(month.idxmin(), may.loc[may.dst.idxmin(), "t_idx"])
    results.append(f"5月最低 {month.min():g} [{GRID[month.idxmin()]:%m-%d %H},+1h) UTC")
    return "; ".join(results), did


def influence(did):
    edges = csv(P+"snapshot_edges.csv").query("snapshot_id=='S2'")
    mlat = csv("data/station_summary_qc.csv").set_index("code").mlat_deg.abs()
    u,v = edges.code_u.map(mlat), edges.code_v.map(mlat)
    cross = ((u>=60)&(v<40)) | ((v>=60)&(u<40))
    same(cross, edges.is_cross_lat_hl)
    require((edges.pearson_r>=.7).all() and len(set(map(frozenset,
            zip(edges.code_u, edges.code_v))))==len(edges), "S2 边")
    deleted = csv(L+"s2_station_deletion.csv").set_index("code")
    same(sorted(deleted.index), sorted(mlat.index))
    for code,row in deleted.iterrows():
        keep = (edges.code_u!=code)&(edges.code_v!=code)
        same([keep.sum(), (keep&cross).sum()],
             [row.total_edges_after_delete, row.cross_lat_edges_after_delete])
    pairs = csv(L+"pair_station_deletion.csv")
    tab = csv(L+"loso_station_influence.csv").set_index("code").loc[mlat.index]
    for (label,key),d in did.items():
        grp = pairs[pairs.control_type==label]
        for kind in ["orig","deleted"]:
            mat = grp.pivot(index="code",columns="event_id",values=f"did_{key}_{kind}").loc[mlat.index]
            same(mat.columns, d.index)
            if kind=="orig":
                same(mat, np.tile(d,(len(mlat),1)), 5.01e-7)
            else:
                same(mat.mean(1,skipna=False), tab[label+"_did_"+key+"_loso"], 5.01e-7)
    return f"S2 {len(edges)} 边，跨纬 {cross.sum()}，删 LRV 后 {deleted.loc['LRV','cross_lat_edges_after_delete']}，{len(pairs)} 对×站记录"


def substorm():
    table = csv(S+"events_and_controls_utc.csv")
    pairs = table[table.matched].set_index("event_id")
    e = csv(S+"per_event_table.csv").set_index("event_id")
    same(pairs.index, e.index)
    same(pairs.onset_utc_str, e.onset_utc_str)
    same(pairs.control_utc, e.control_utc)
    a,b = [pd.to_datetime(s, utc=True) for s in [e.onset_utc_str,e.control_utc]]
    for z, idx in [(a,pairs.onset_idx),(b,pairs.control_idx)]:
        same((z-GRID[pos(2022)])/pd.Timedelta(minutes=1), idx)
        require((z.dt.year==2022).all(), "2022")
    require(((a.dt.month==b.dt.month)&(a.dt.day!=b.dt.day)&(a.dt.time==b.dt.time)).all()
            and ((np.diff(np.sort(pairs.control_idx)))>=180).all() and
            (pairs.dt_since_prev_p2_h>=3).all(), "SOPHIE 配对约束")
    curve = csv(S+"superposed_curves_1min.csv").set_index("lag_min")
    comp = csv(S+"paired_H_vs_dH_comparison.csv")
    days = a.dt.normalize()
    info = [f"{len(e)}/{len(table)} 配对，{days.nunique()} 个事件日"]
    base = e["sub_D_base_-55_-35"]-e["ctrl_D_base_-55_-35"]
    for j,(tag,limits,lo,hi) in enumerate([("pre","-15_-5",-15,-5), ("post","+5_+15",5,15),
            ("latepost","+20_+35",20,35), ("strictpost","+31_+45",31,45)]):
        row = comp.iloc[j]
        same([len(e),days.nunique()], [row.n_events,row.n_event_dates])
        d = e[f"sub_D_{tag}_{limits}"]-e[f"ctrl_D_{tag}_{limits}"]-base
        same(d, e["DiD_"+tag], 2.51e-6)
        h = e[f"DiD_{tag}_levelH"]
        same(h-e["DiD_"+tag], e["DiD_H_minus_dH_"+tag], 1.51e-6)
        # H 的逐事件四个窗均值未导出，用独立分钟曲线重建 H 和 ΔH 的总体均值
        for key,values in [("dH",d),("H_level",h)]:
            c = curve[key+"_r07_sub_mean"] - curve[key+"_r07_ctrl_mean"]
            same(c.loc[lo:hi].mean()-c.loc[-55:-35].mean(),values.mean(),2.6e-6)
        for name,vals,off in [("dH",d,1000),("H_level",h,7000),("paired_H_minus_dH",h-d,25000)]:
            same(vals.mean(),row[name+"_did_mean"],1.5e-6)
            grouped = vals.groupby(days).agg(["sum","size"])
            k = len(grouped)
            ids = np.random.default_rng(20261224+off+j).integers(k,size=(2000,k))
            draws = grouped["sum"].to_numpy()[ids].sum(1)/grouped["size"].to_numpy()[ids].sum(1)
            prefix = name + ("_" if off==25000 else "_did_")
            same(np.quantile(draws,[.025,.975]),[row[prefix+"ci95_lo"],row[prefix+"ci95_hi"]],2.6e-6)
        info.append(f"{tag} ΔH/H={d.mean():+.6f}/{h.mean():+.6f}")
    return ", ".join(info)


def pulse():
    e = csv("pulse/pulse_per_event_results.csv")
    c = csv("pulse/event-times.csv")
    same(e.event_id,c.id)
    same(e.utc_catalog,c.utc)
    same(e.date,c.date)
    s = csv("pulse/pulse_summary_metrics.csv").set_index("metric")
    v = e[e.status=="VALID"]
    info = [f"{len(v)}/{len(e)} 有效"]
    for key in ["main_dN_r07","cm_removed_r07"]:
        x = v[key+"_post"]-v[key+"_pre"]
        same(x,v[key+"_diff"],1.51e-5)
        same([x.size,(x>0).sum(),x.mean()],s.loc[key,["n_events","n_increased","diff_mean"]],1.51e-5)
        info.append(f"{key} Δ={x.mean():+.5f} 上升 {(x>0).sum()}")
    return ", ".join(info)


def risk(t):
    target = "risk/"
    f = P+"forecast_features.csv.gz"
    same(sha(path(f)), js(target+"input_hashes.json")["forecast_features_csv_gz"]["sha256"])
    grid(csv(f,usecols=["t_idx","time_start_utc","time_end_utc"]),2012,2025)
    dst = t.dst.to_numpy()
    metrics = csv(target+"metrics_summary.csv").set_index(["split","model_id"])
    out = []
    for name,lo,hi in [("val_2022",2022,2023),("test_2023_2024",2023,2025)]:
        p = csv(target+"predictions_"+name+".csv.gz")
        ix = grid(p,lo,hi)
        same(p.dst_t,dst[ix])
        mask = eligible(dst,-50)[ix] & (ix>=ix[0]+36) & (ix<=ix[-1]-3)
        same(p.is_eligible_eval,mask)
        y = np.isin(ix[mask,None]+[1,2,3],crossings(dst,-50,lo,hi)).any(1)
        same(p.y_3h_cross50[mask],y.astype(int))
        scores = {}
        for col in [k for k in p.columns if k.startswith("p_")]:
            row = metrics.loc[(name.split("_")[0],col[2:])]
            prob = p.loc[mask,col].to_numpy()
            require(((prob>=0)&(prob<=1)).all(),"概率范围")
            order = np.argsort(-prob)
            # 同分时最后一行给出该分数阈值的精确率
            ends = np.r_[np.diff(prob[order])!=0,True]
            tp = y[order].cumsum()[ends]
            ap = (np.diff(np.r_[0,tp])*(tp/(np.flatnonzero(ends)+1))).sum()/y.sum()
            same([len(y),y.sum(),ap,((y-prob)**2).mean()],
                 [row.n_eligible,row.n_positive,row.ap,row.brier], 1e-10, col)
            if lo==2022:
                same(np.quantile(prob,.99),row.threshold_p99_val2022,1e-10)
            scores[col[2:]] = ap
        require(len(scores)==6,"风险模型数")
        out.append(f"{name} 阳性 {y.sum()}/{len(y)}，logreg C−B ΔAP={scores['logreg_C']-scores['logreg_B']:+.6f}")
    return ", ".join(out)


def short():
    keys = ["model","seed","split","phase","horizon"]
    a = csv("short/event_audit.csv")
    require(a.event_id.is_unique, "事件拆分")
    same(a.event_id,csv("pulse/event-times.csv").id)
    e = csv("short/event_error_sums.csv")
    e = e[(e.split=="test")&(e.phase=="all")]
    ms = csv("short/metrics_by_seed.csv").set_index(keys)
    s = csv("short/metrics_summary.csv").set_index(["model","split","phase","horizon"])
    n = a[a.split=="test"].set_index("event_id").n_valid_windows
    scores = {}
    for k,g in e.groupby(keys):
        same(g.set_index("event_id").sort_index().n,n)
        vals = np.sqrt(g.sse.sum()/g.n.sum()), g.sae.sum()/g.n.sum(), np.sqrt(g.sse/g.n).mean()
        same(vals, ms.loc[k,["rmse","mae","event_rmse_mean"]].to_numpy(float),1e-7)
        scores.setdefault((k[0],*k[2:]),[]).append(vals)
    for k,vals in scores.items():
        same(np.mean(vals,axis=0),s.loc[k,["rmse_mean","mae_mean","event_rmse_mean"]].to_numpy(float),1e-7)
    out = []
    for h in [5,10,15]:
        d,i = [np.mean(scores["gnn_"+m,"test","all",h],axis=0) for m in ["dynamic","identity"]]
        out.append(f"{h}min {d[0]-i[0]:+.4f}/{d[2]-i[2]:+.4f}")
    return f"{len(n)}个测试事件 {n.sum()}窗，动态−单位 RMSE 窗等权/事件等权 " + ", ".join(out)


OBS = "gnn_dynamic_obs"
MODELS = ["persistence","obrien_mcpherron_2000","ridge_dst_sw","mlp_dst_sw",
          "nograph_station_gru","gnn_identity","gnn_static_geo","gnn_dynamic_perm",OBS]
SEEDS = [42,123,456]
H = [1,2,3]


def splits():
    m = js(M+"metadata.json")
    same(m["config"]["test_seeds"], SEEDS)
    same(m["config"]["horizons"], H)
    same(m["station_codes"],js("data/selected_stations.json")["codes"])
    hist = m["config"]["history_hours"]+m["config"]["baseline_window"]
    same(hist,m["isolation_hours"])
    same(hist,60)
    indices = []
    for name,(lo,hi) in SPLITS.items():
        tag = name.split("_")[0]
        idx = np.arange(pos(lo)+hist-1,(len(GRID) if hi==2025 else pos(hi))-max(H))
        same(len(idx),m["split_counts"][tag])
        same([i.strftime("%Y-%m-%dT%H") for i in GRID[idx[[0,-1]]]], m["split_time_ranges"][tag])
        if indices:
            require(indices[-1][-1]+max(H)<idx[0]-hist+1,"跨切分")
        indices.append(idx)
    return indices


def validate_log():
    meta = js(M+"metadata.json")
    trials = csv(A+"results.tsv",sep="\t",comment="#")
    best = trials.metric.iloc[0]
    for k,row in trials.iterrows():
        same(row.metric-best, row.delta, 1.6e-6)
        if k:
            require((row.status=="keep") == (row.metric<best), "搜索记录")
        best = min(row.metric,best)
    q = js(A+"qc_val_comparison.json")
    same(best,q["original_hourly_npz"]["val_rmse_mean3"],1e-6)
    v = q["qc_hourly_npz"]
    same(v["sha256"],meta["data_sha256"])
    score = np.mean([v["val_rmse_h"+str(h)] for h in H])
    run = csv(M+"metrics_per_seed.csv").set_index(["model","seed"])
    require(set(run.index)=={(m,i) for m in MODELS for i in SEEDS} and run.index.is_unique, "模型种子清单")
    for m in MODELS:
        same(run.loc[m].num_params, [meta["param_counts"][m]]*len(SEEDS))
    require(len({meta["param_counts"][m] for m in MODELS if m.startswith("gnn_")})==1, "GNN 参数量")
    same(score, run.loc[(OBS,42),"val_rmse_mean3"],1.1e-6)
    same(v["best_epoch"], run.loc[(OBS,42),"best_epoch"])
    frozen = csv("model/logs/frozen_training.csv").set_index(["model","seed"]).sort_index()
    same(len(frozen),len(run))
    for col in frozen:
        same(frozen[col],run.sort_index()[col],1e-9,"训练摘录 "+col)
    vq,ve = [js("model/logs/"+key+"_verify.json") for key in ["qc","iter6"]]
    same(vq["val_metrics"]["rmse_mean3"],score,1.1e-6)
    same(ve["val_metrics"]["rmse_mean3"],trials.metric.iloc[-1],1.1e-6)
    same(vq["best_epoch"],run.loc[(OBS,42),"best_epoch"])
    prov=js("model/logs/provenance.json")
    same(prov["controls_file"],sha(path(P+"controls_dst50_nonoverlap.csv")))
    same(prov["remote_qc_file"],meta["data_sha256"])
    same(prov["local_qc_file"],js("data/hourly_qc_report.json")["output_sha256"])
    snap=prov["snapshot_at_handoff"]
    require(snap["local"]["arrays"]==snap["remote"]["arrays"],"两机数组快照")
    ids = splits()
    return f"27行训练摘录，原始验证最小 {best:.6f}，QC seed42 验证 {score:.6f}，四图同参 {meta['param_counts'][OBS]}，三切分 {list(map(len,ids))}"


def predictions(t):
    ix = splits()[-1]
    dst = t.dst.to_numpy()
    truth = dst[ix[:,None]+[0,1,2,3]]
    all_pred = {}
    # 按原表连续分组读取，避免同时加载全部模型
    for batch in csv(M+"predictions_test.csv.gz",chunksize=len(ix)):
        require(batch.model.nunique()==1 and batch.seed.nunique()==1,"预测分组不连续")
        k = (batch.model.iloc[0],int(batch.seed.iloc[0]))
        require(k not in all_pred,"重复模型种子")
        same(hours(batch.time_utc),ix,what=str(k)+" UTC")
        same(batch[["obs_t","obs_h1","obs_h2","obs_h3"]],truth,what=str(k)+" 观测与目标")
        pred = batch[["pred_h1","pred_h2","pred_h3"]].to_numpy()
        require(np.isfinite(pred).all(),"预测含缺测")
        all_pred[k] = pred
    require(set(all_pred)=={(m,i) for m in MODELS for i in SEEDS},"模型或种子缺失")
    for m in MODELS:
        all_pred[m,"ensemble"] = np.mean([all_pred[m,s] for s in SEEDS],axis=0)
    # 冻结驱动解析基线独立计算，并验证缺测时回退
    p,b,v = [t[k].to_numpy()[ix] for k in ("pressure","bz","speed")]
    e = np.maximum(0,-b)*v/1000
    tau = 2.4*np.exp(9.74/(4.69+e))
    eq = 7.26*np.sqrt(p)-11-4.4*np.maximum(e-.49,0)*tau
    ring = eq[:,None]+(dst[ix]-eq)[:,None]*np.exp(-np.array(H)/tau[:,None])
    valid = np.isfinite(ring).all(1)
    pers = np.repeat(dst[ix,None],3,1)
    for s in SEEDS:
        same(pers,all_pred["persistence",s])
        same(np.where(valid[:,None],ring,pers),all_pred[MODELS[1],s],8e-5,"环电流")
    return (ix,truth[:,1:],all_pred), f"{len(MODELS)}×{len(SEEDS)}×{len(ix)} 行 UTC 及三时效标签，环电流回退 {(~valid).sum()} 行"


def rmse(p,y):
    return np.sqrt(((p-y)**2).mean(0))


def scores(data):
    ix,y,preds = data
    per = csv(M+"metrics_per_seed.csv").set_index(["model","seed"])
    summ = csv(M+"metrics_summary.csv").set_index("model")
    ex = csv(M+"metrics_ex_may2024.csv").set_index("model")
    yr = csv(M+"metrics_by_year_2023_2024.csv").set_index(["model","year"])
    base = rmse(preds["persistence",42],y)
    recheck = csv("model/recheck/ensemble_metrics.csv").set_index(["model","horizon"])
    worst = np.zeros(3)
    out = []
    keep = (ix+3<pos("2024-05-09"))|(ix>=pos("2024-05-15"))
    for m in MODELS:
        for seed in SEEDS:
            p = preds[m,seed]
            r = np.array([np.corrcoef(u,v)[0,1] for u,v in zip(p.T,y.T)])
            root = rmse(p,y)
            metrics = {"rmse":root, "mae":abs(p-y).mean(0), "r":r,
                       "skill_rmse":1-root/base, "skill_mse":1-(root/base)**2}
            row = per.loc[m,seed]
            same(len(ix),row.n_samples)
            for j,(k,val) in enumerate(metrics.items()):
                x = np.r_[val,val.mean()]
                ref = row[[k+"_"+h for h in ["h1","h2","h3","mean3"]]].to_numpy(float)
                same(x,ref,1.5e-7 if k=="r" else 8e-5,m+" "+str(seed)+" "+k)
                if j<3:
                    worst[j] = max(worst[j],max(abs(x-ref)))
        for mask,row,key in [(np.ones(len(ix),bool),summ.loc[m],None),(keep,ex.loc[m],"n_samples_ex_may2024"),
                *[(GRID[ix].year==year,yr.loc[(m,year)],"n_samples") for year in (2023,2024)]]:
            if key:
                same(mask.sum(), row[key])
            R = np.stack([rmse(preds[m,s][mask],y[mask]) for s in SEEDS])
            ens = rmse(preds[m,"ensemble"][mask],y[mask])
            same(np.r_[R.mean(0),R.mean(),ens.mean()],row[["rmse_h1_mean","rmse_h2_mean","rmse_h3_mean","rmse_mean3_mean","ens_rmse_mean3"]].to_numpy(float),8e-5)
        p = preds[m,"ensemble"]
        x = np.stack([rmse(p,y),np.abs(p-y).mean(0),
                      [np.corrcoef(u,v)[0,1] for u,v in zip(p.T,y.T)]],1)
        same(np.vstack([x,x.mean(0)]),recheck.loc[m].loc[["h1","h2","h3","mean3"],
             ["rmse_nT","mae_nT","r"]],3e-6,m+" recheck")
        out.append(f"{m} {np.mean([rmse(preds[m,s],y) for s in SEEDS]):.5f}/{rmse(preds[m,'ensemble'],y).mean():.5f}")
    return "种子分数均值/集成分数 " + ", ".join(out) + "，最大绝对偏差 RMSE/MAE/r " + "/".join(f"{x:.2g}" for x in worst)


def may_test(data):
    ix,y,preds = data
    may = csv(M+"may2024_underestimation.csv").set_index(["model","seed","horizon"])
    real_time = csv("model/recheck/may2024_ensemble_minima.csv").set_index(["model","h"])
    diffs = []
    for (m,s),pred in preds.items():
        for k,h in enumerate(H):
            row = may.loc[m,str(s),"h"+str(h)]
            ids = np.flatnonzero((ix+h>=pos("2024-05"))&(ix+h<pos("2024-06")))
            a,b = ids[y[ids,k].argmin()],ids[pred[ids,k].argmin()]
            diff = pred[b,k]-y[a,k]
            same([pos(row.obs_min_time_utc),pos(row.pred_min_time_utc),row.peak_timing_lag_h],
                 [ix[a]+h,ix[b]+h,b-a])
            same([y[a,k],pred[b,k],diff,pred[a,k],pred[a,k]-y[a,k]],
                 [row.obs_min_nT,row.pred_min_nT,row.underestimation_min_nT,row.pred_at_obs_peak_nT,
                  row.underestimation_at_peak_nT],8e-5)
            if s=="ensemble":
                z = real_time.loc[(m,h)]
                same(hours(pd.Series([z.obs_start_utc,z.obs_end_utc,z.pred_start_utc,z.pred_end_utc,
                                      z.issue_end_at_obs_min_utc])),
                     [ix[a]+h,ix[a]+h+1,ix[b]+h,ix[b]+h+1,ix[a]+1])
                same([diff,pred[a,k]-y[a,k]],[z.min_error_nT,z.error_at_obs_min_nT],8e-5)
            if (m,s)==(OBS,"ensemble"):
                diffs.append(f"{diff:+.3f}/{pred[a,k]-y[a,k]:+.3f}")
    return "按目标小时筛选，实测动态图集成 1/2/3h 最低值差/同步差 nT " + ", ".join(diffs)


def interpretation(data):
    _,y,preds = data
    prefix = "model/interpretation/"
    report = js(prefix+"interpretation_summary.json")
    for s in SEEDS:
        row = report["checkpoint_verification"][str(s)]
        val = rmse(preds[OBS,s],y).mean()
        same([val,val], [row["reproduced_test_rmse_mean3"],row["main_test_rmse_mean3"]],8e-5)
    frames = csv(prefix+"occlusion_per_timestamp.csv")
    ids = csv(P+"controls_dst50_nonoverlap.csv").event_id
    same(sorted(frames.event_id.unique()),sorted(ids))
    same(frames.groupby("event_id").lead_h.agg(lambda x: sorted(x)==[1,2]),np.ones(len(ids),bool))
    # 按原训练结果的单精度先做时次内相减，再在双精度下聚合
    diff = frames.top1_shift_nT.astype("f4") - frames.all_valid_mean_shift_nT.astype("f4")
    same(diff,frames.top1_minus_all_mean_nT,1e-12)
    gap = diff.astype(float).groupby(frames.event_id).mean()
    same(gap.mean(),report["occlusion_summary"]["paired_top1_minus_all_mean_nT"],1e-9)
    grp = csv(prefix+"event_pre12h_group_attention.csv")
    ref = csv(prefix+"region_enrichment_summary.csv").set_index("group")
    for name,g in grp.groupby("group"):
        diff = ((g.storm_w-g.storm_n_valid_group/g.storm_n_valid_total)
              - (g.ctrl_w-g.ctrl_n_valid_group/g.ctrl_n_valid_total))
        same(diff.groupby(g.event_id).mean().mean(),ref.loc[name,"paired_diff_excess_mean"],1e-7)
    return f"{len(ids)} 事件 × 2 时次，读出权重最高站遮蔽变化相对全站均值 {gap.mean():+.6f} nT"


def paired(data):
    ix,y,preds = data
    tab = csv(M+"bootstrap_paired_ci.csv").set_index(["comparison","eval_type","horizon"])
    # 环形重叠块的均方误差，按 48 小时卷积，末块保留全部 48 行
    block = 48
    rng = np.random.default_rng(20261223)
    take = rng.integers(len(y),size=(2000,int(np.ceil(len(y)/block))))
    def boot(pred,n):
        values = []
        for err in ((pred-y)**2).T:
            e2 = np.convolve(np.r_[err,err[:block-1]],np.ones(block)/block,mode="valid")
            values.append(np.sqrt(e2[take[:n]].mean(1)))
        return np.vstack([*values,np.mean(values,axis=0)])
    info,checked = [],0
    for s in ["ensemble",*SEEDS]:
        ens = s=="ensemble"
        n = 2000 if ens else 1000
        ref = boot(preds[OBS,s],n)
        for m in MODELS[:-1]:
            diff = ref-boot(preds[m,s],n)
            point = rmse(preds[OBS,s],y)-rmse(preds[m,s],y)
            for j,h in enumerate(["h1","h2","h3","mean3"]):
                if not ens and j<3:
                    continue
                r = tab.loc[OBS+"_vs_"+m,"seed_"+str(s),h]
                x = point[j] if j<3 else point.mean()
                lo,hi = np.percentile(diff[j],[2.5,97.5])
                same([block,n,x,lo,hi],[r.block_len_h,r.n_boot,r.delta_rmse,r.delta_ci95_lo,r.delta_ci95_hi],3e-6)
                checked += 1
                if ens and j==3 and m in MODELS[4:]:
                    info.append(f"−{m} {x:+.6f} [{lo:+.6f},{hi:+.6f}]")
    same(checked,len(tab))
    return f"{checked} 个配对区间，集成三时效均值差(nT) 动态 " + ", ".join(info)


def alerts(data,t):
    ix,_,preds = data
    dst = t.dst.to_numpy()
    keys = ["model","threshold_nT"]
    cooldown = csv(M+"warning_at_risk_3h_cooldown_summary.csv").set_index(keys+["seed_basis"])
    book = csv(M+"warning_at_risk_3h_cooldown_ledger.csv")
    frozen = csv(M+"warning_audit_frozen_24h_summary.csv").set_index(keys+["mode"])
    out,zero = [],0
    for th in (-50,-100):
        events = crossings(dst,th)
        ok = eligible(dst,th)[ix]
        require(np.isin(events[:,None]-H,ix).all(),"事件缺发布时次")
        for (m,s),p in preds.items():
            ens = s=="ensemble"
            basis = "ensemble_mean_"+str(SEEDS) if ens else "seed_"+str(s)
            r = cooldown.loc[m,th,basis]
            fired = ix[ok & (p.astype("f4").min(1)<=th)]
            issued = []
            for i in fired:
                if not issued or i-issued[-1]>=3:
                    issued.append(i)
            ev = set(events)
            matched = {}
            for issue in issued:
                for h in H:
                    if issue+h in ev:
                        matched[issue] = issue+h
                        ev.remove(issue+h)
                        break
            n,k = len(issued),len(matched)
            same([ok.sum(),len(fired),len(events),k,len(ev),n,n-k],
                 [r.n_at_risk_hours,r.n_raw_triggers,r.n_events,r.hits,r.misses,r.n_alerts,r.false_alarms],
                 what=f"{m} {s} {th} 冷却")
            same([sum(v-u==h for u,v in matched.items()) for h in H],[r.lead_1h,r.lead_2h,r.lead_3h])
            if n:
                same((n-k)/n,r.far,1e-10)
            elif r.far==0:
                zero += 1
            if not ens:
                continue
            if m!="persistence":
                ledger = book[(book.model==m)&(book.threshold_nT==th)]
                same(hours(ledger.alert_issue_utc.dropna()),np.array(issued,dtype=int))
                hits = ledger[ledger.record_type=="ALERT_HIT"]
                same(hours(hits.alert_issue_utc),list(matched))
                same(hours(hits.event_time_utc),list(matched.values()))
                same(sorted(hours(ledger.event_time_utc.dropna())),events)
            if m==OBS:
                leads = np.array(list(matched.values()))-list(matched)
                out.append(f"{th} 资格{ok.sum()} 触发{len(fired)} 发报{n} 中{k} 漏{len(ev)} 虚{n-k} 起点提前0h {(leads==1).sum()}")
            # 冻结口径按相邻触发间距合并。逐簇匹配任一触发点，区别于固定冷却。
            for width,mode in [(1,"pre_1h"),(3,"pre_upto_3h")]:
                r = frozen.loc[m,th,mode]
                raw = ix[(dst[ix]>th)&(p[:,:width].astype("f4").min(1)<=th)]
                clusters = np.split(raw,np.flatnonzero(np.diff(raw)>24)+1) if len(raw) else []
                ev = set(events)
                for c in clusters:
                    options = ev.intersection((c[:,None]+H[:width]).ravel())
                    if options:
                        ev.remove(min(options))
                hit = len(events)-len(ev)
                same([len(clusters),hit,len(ev),len(clusters)-hit],
                     [r.n_merged_alerts,r.hits,r.misses,r.false_alarms])
    same([len(cooldown),len(frozen)],[len(preds)*2,len(MODELS)*4])
    if zero:
        print(f"  WARN 冷却汇总 {zero} 行零报警却写 FAR=0，应按未定义处理。")
    return f"冷却{len(cooldown)}组及24h合并{len(frozen)}组，动态图集成 " + ", ".join(out)


def zip_platform_hashes(file):
    """同一份 NPZ 只在内存中切换中央目录的 'version made by' 平台字节。"""
    h = hashlib.sha256()
    with zipfile.ZipFile(file) as z, file.open("rb") as f:
        while f.tell()<z.start_dir:
            h.update(f.read(min(1<<20,z.start_dir-f.tell())))
        tail = bytearray(f.read())
        for os_id in (3,0):
            i = 0
            for _ in z.infolist():
                require(tail[i:i+4]==b"PK\x01\x02","ZIP 中央目录")
                tail[i+5] = os_id
                i += 46+sum(struct.unpack_from("<HHH",tail,i+28))
            copy = h.copy()
            copy.update(tail)
            yield copy.hexdigest()


def qc(file,t):
    SOURCES.add("本地指定 hourly_qc.npz")
    ref = js("data/hourly_qc_version_diff.json")["per_array_sha256_hourly_qc"]
    ms,win = zip_platform_hashes(file)
    if ms==js("data/hourly_qc_report.json")["output_sha256"]:
        same(win,js(M+"metadata.json")["data_sha256"])
        print(f"  ZIP create_system=3/0 → {ms[:16]} / {win[:16]}，与两处原哈希一致")
    else:
        print("  WARN 打包字节不同，继续比较数组内容")
    with np.load(file,allow_pickle=False) as z:
        same(sorted(z.files),sorted(ref))
        for key in z.files:
            a = np.ascontiguousarray(z[key])
            h = hashlib.sha256((str(a.dtype)+str(a.shape)).encode("ascii"))
            h.update(a.view("u1"))
            same(h.hexdigest(),ref[key],what=key+" 摘要")
            if key=="B":
                B = a
            del a
        same(z["time"],GRID.tz_localize(None).values.astype("datetime64[h]"))
        codes = z["codes"]
        lat = abs(z["mlat"])
        same(codes,js(M+"metadata.json")["station_codes"])
        for key in ["dst","bz","speed","pressure"]:
            sl = slice(pos(2020),None)
            require(np.allclose(z[key][sl], t[key].to_numpy()[sl], rtol=0, atol=1e-9,
                                equal_nan=True), "QC 与小时表 "+key)
    year = csv("data/yearly_coverage_qc.csv").set_index("code").loc[codes]
    exact = []
    for col,(lo,hi) in SPLITS.items():
        field = B[pos(lo):(pos(hi) if hi<2025 else None)]
        ratios = np.isfinite(field).all(2).mean(0)
        same(ratios,year[col],5.001e-5)
        exact.append(f"{ratios.mean():.6%}")
    # 直接由 H 差分重建全部配对窗，逐站扣除两端的有效站对和边
    controls = {tag:csv(P+"controls_"+s+"dst50_nonoverlap.csv").sort_values("event_id")
                for tag,s in (("quiet",""),("at_risk","at_risk_"))}
    anchors = np.unique(np.concatenate([c[["event_t_idx","control_t_idx"]].values.ravel()
                                        for c in controls.values()]))
    ids = np.unique(anchors[:,None]+np.r_[-24:-14,-3:0])
    require(all(pos(k["step_utc"]) < ids.min()-12 for k in
                js("data/hourly_qc_report.json")["baseline_step_transitions_preserved"]),
            "检查跨阶跃差分")
    cross = (lat[:,None]>=60)&(lat[None,:]<40)
    cross |= cross.T.copy()
    out = np.empty((len(ids),2,len(codes)))
    counts = np.empty((len(ids),4),int)
    for i,j in enumerate(ids):
        b = B[j-12:j+1]
        d = np.diff(np.hypot(b[:,:,0],b[:,:,1]),axis=0)
        mask = np.isfinite(d).astype(float)
        z = np.nan_to_num(d)
        def dot(x,y):
            return np.einsum("ki,kj->ij",x,y)
        n = dot(mask,mask)
        den = n.clip(min=1)
        sx = dot(z,mask)
        var = dot(z*z,mask)-sx*sx/den
        cov = dot(z,z)-sx*sx.T/den
        good = (n>=10)&(var>den*1e-12)&(var.T>den*1e-12)
        np.fill_diagonal(good,False)
        edge = good & (cov>=.7*np.sqrt(var.clip(min=0)*var.T.clip(min=0)))
        for k,m in enumerate([np.ones_like(good),cross]):
            valid, ed = m&good, m&edge
            nv,ne = valid.sum()//2,ed.sum()//2
            counts[i,k*2:k*2+2] = nv,ne
            out[i,k] = (ne-ed.sum(1))/(nv-valid.sum(1))
    same(counts,t.loc[ids,["raw_t70_n_possible_edges","raw_t70_n_edges",
                          "raw_t70_n_possible_hl","raw_t70_n_edges_hl"]],what="QC 站对计数")
    pairs = csv(L+"pair_station_deletion.csv")
    def change(ix):
        return (out[np.searchsorted(ids,ix[:,None]+np.arange(-3,0))].mean(1)
              - out[np.searchsorted(ids,ix[:,None]+np.arange(-24,-14))].mean(1))
    for typ,c in controls.items():
        deleted = change(c.event_t_idx.values)-change(c.control_t_idx.values)
        for k,key in enumerate(["rho","rho_hl"]):
            mat = pairs[pairs.control_type==typ].pivot(index="event_id",columns="code",
                         values="did_"+key+"_deleted").loc[c.event_id,codes]
            same(deleted[:,k],mat,5.01e-7,typ+key)
    return f"{len(ref)} 数组摘要，覆盖率 {', '.join(exact)}，{len(ids)} 小时边与有效站对，逐对删站 {len(pairs)} 行×2"


def jumps(t):
    # 从边数和可能站对数作一阶差分，不调用模块内的检测器。
    a = csv("jumps/pair_peaks.csv")
    ci = csv("jumps/paired_ci.csv").set_index("control")
    change = t.edge_density.diff().to_numpy()
    event = a.event_t_idx.to_numpy()
    def peak(ix):
        return change[ix[:,None]+np.arange(-3,0)].max(axis=1)
    same(peak(event), a.peak, 2e-14)
    sample = np.random.default_rng(20261223).integers(0,len(a),size=(10000,len(a)))
    out = []
    for label,prefix in [("quiet",""),("at_risk","at_risk_")]:
        control = csv(P+"controls_"+prefix+"dst50_nonoverlap.csv").sort_values("event_id")
        same(event,control.event_t_idx)
        same(a[label+"_t_idx"],control.control_t_idx)
        diff = peak(event)-peak(control.control_t_idx.to_numpy())
        same(diff,a[label+"_event_minus_control"],2e-14)
        stats = [len(a),diff.mean(),*np.quantile(diff[sample].mean(axis=1),[.025,.975])]
        same(stats,ci.loc[label,["n_pairs","mean_paired_difference","ci95_low","ci95_high"]],2e-14)
        out.append(f"{label} {diff.mean():+.6f}")
    # 训练期的合格时段来自归档掩码。测试段完全按 Dst 重建。
    rho = csv(P+"forecast_features.csv.gz",usecols=["raw_t70_edge_density"],
              float_precision="round_trip").raw_t70_edge_density.to_numpy()
    runs = csv("jumps/train_eligible_runs.csv")
    idx = np.concatenate([np.arange(i,j) for i,j in zip(runs.first_t_idx,runs.stop_exclusive_t_idx)])
    require(idx.min()>=59 and idx.max()<pos(2022)-3 and (np.diff(idx)>0).all(),"训练时段越界或重叠")
    limit = np.quantile(rho[idx]-rho[idx-1],.99)
    params = csv("jumps/thresholds.csv").set_index("signal").loc["jump"]
    same([len(idx), limit],[params.train_hours,params.threshold],1e-14)
    dst = t.dst.to_numpy()
    ix = np.arange(pos(2023)+59,len(GRID)-3)
    ix = ix[eligible(dst,-50)[ix]]
    raw = ix[change[ix]>=limit]
    issue = []
    for i in raw:
        if not issue or i-issue[-1]>=3:
            issue.append(i)
    def test(name):
        frame = csv("jumps/"+name+".csv")
        return frame[(frame.split=="test_2023_2024") & (frame.signal=="jump")]
    log = test("alerts")
    same(log.issue_t_idx,issue)
    same(hours(log.release_utc),np.array(issue)+1)
    ev = crossings(dst,-50)
    hit = np.isin(np.array(issue)[:,None]+np.arange(1,4),ev).any(axis=1)
    same(log.outcome=="hit",hit)
    n = int(hit.sum())
    row = test("alert_summary").iloc[0]
    same([len(ix),len(raw),len(issue),n,len(ev)-n,len(issue)-n],
         row[["n_at_risk_hours","n_raw_triggers","n_alerts","hits","misses","false_alarms"]].to_numpy(int))
    return "，".join(out)+f"，测试发报 {len(issue)} 命中 {n} 虚警 {len(issue)-n}"


def external():
    root="extdata/reports/"
    rep=js(root+"summary.json")
    st=csv(root+"stations.csv")
    hr=csv(root+"hourly_coverage.csv")
    ev=csv(root+"crossings.csv")
    same(st.code,js("data/selected_stations.json")["codes"])
    same(pd.to_datetime(hr.time_utc).to_numpy(),np.arange(np.datetime64('2025-01-01T00'),
         np.datetime64('2026-01-01T00'),np.timedelta64(1,"h")))
    same(np.flatnonzero(hr.eligible.to_numpy()),np.arange(59,len(hr)-3))
    same(st.valid_xyz.sum(),hr.active.sum())
    same([len(hr),hr.eligible.sum(),hr.active.sum(),len(hr)*len(st),(hr.positive_edges==0).sum()],
         [rep["n_hours"],rep["issues"],rep["xyz_valid"],rep["xyz_total"],rep["zero_edge_issues"]])
    same(sorted(st[st.valid_xyz>0].code),sorted(rep["active_codes"]))
    out=[]
    for th,g in ev.groupby("threshold_nT"):
        ref=rep["first_crossings"][str(th)]
        c=g[g.status=="confirmed"]
        cens=g[g.status=="left_censored"]
        same(len(c),ref["confirmed"])
        same(cens.time_utc,ref["censored"])
        same(hr.time_utc.to_numpy()[g["index"]],g.time_utc)
        require((c.onset_nT<=th).all() and (c.observed_prior_hours==24).all() and
                (cens.observed_prior_hours<24).all(),"左删失")
        out.append(f"{th} {len(c)}+左删失{len(cens)}")
    return f"{len(rep['active_codes'])}/{len(st)}站，覆盖{hr.active.mean()/len(st):.5%}，台账 "+", ".join(out)


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT,help="evidence 目录，默认脚本上两级")
    ap.add_argument("--qc",type=Path,help="可选本地 hourly_qc.npz")
    args = ap.parse_args()
    ROOT = args.root
    print(f"{platform.system()} {platform.machine()} Python {platform.python_version()} NumPy {np.__version__} pandas {pd.__version__}")
    failed = []
    def check(label,fn,*inputs,dep=""):
        SOURCES.clear()
        try:
            value = fn(*inputs)
            desc = value if isinstance(value,str) else value[1] if label=="预测" else value[0]
            print("PASS",label,desc)
            return value
        except Exception as ex:
            failed.append(label)
            msg = "所需文件不存在" if isinstance(ex,OSError) else str(ex).splitlines()[0][:200]
            print("FAIL",label,type(ex).__name__,msg)
        finally:
            print("  ←",", ".join(sorted(SOURCES)),dep)
    check("覆盖",coverage)
    check("亚暴",substorm)
    check("脉冲",pulse)
    check("短窗",short)
    if (ROOT/"extdata/reports/summary.json").is_file():
        check("2025资料",external)
    check("切分和验证",validate_log)
    def load():
        t = topology()
        return "连续 2020–24 小时，逐行复算总边和跨纬密度",t
    loaded = check("小时表",load)
    if loaded:
        t = loaded[1]
        phys = check("越线",physics,t,dep="+ 小时表")
        if phys:
            check("站点",influence,phys[1],dep="+ 越线配对")
        check("概率",risk,t,dep="+ 小时表")
        if (ROOT/"jumps").is_dir() and any((ROOT/"jumps").glob("*.csv")):
            check("密度跃变",jumps,t,dep="+ 小时表")
        pred = check("预测",predictions,t,dep="+ 小时表")
        if pred:
            for tag,fn in [("误差",scores),("极值",may_test),("配对区间",paired),("解释",interpretation)]:
                check(tag,fn,pred[0],dep="+ 预测")
            check("报警",alerts,pred[0],t,dep="+ 预测及小时表")
        if args.qc:
            check("QC增强",qc,args.qc,t,dep="+ 小时表")
        else:
            print("SKIP QC增强（未提供 --qc）")
    print("失败项 "+str(failed)+"，已略过依赖失败项的检查。" if failed else "本次已执行的检查均通过。", "未训练。")
    return int(bool(failed))


if __name__=="__main__":
    raise SystemExit(main())
