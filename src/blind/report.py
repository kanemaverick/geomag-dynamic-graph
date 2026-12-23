"""Assemble the Chinese numerical report from the audited tables."""
from pathlib import Path
import csv
import json

from protocol import BLIND,MODELS


def get(table):
    with Path(f"tables/{table}.csv").open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def p(x,places=4):
    return f"{float(x):.{places}f}" if x!="NA" else x


def report():
    title="无历史 Dst " if BLIND else "一小时 Dst 延迟"
    dyn="gnn_dynamic_obs"
    means=[r for r in get("mean3") if r["period"]=="all" and r["seed"]=="ensemble"]
    alerts=[r for r in get("alerts") if r["seed"]=="ensemble" and r["model"] in (dyn,"regular_dynamic_obs")]
    pairs=[r for r in get("paired_ci") if r["h"]=="mean3" and r["period"]=="all" and r["seed"]=="ensemble"]
    main,=[r for r in pairs if r["right"]=="gnn_identity"]
    vd=[r for r in get("versus_regular") if r["period"]=="all" and r["h"]=="mean3"]
    tr=get("training")
    cfg=json.loads(Path("outputs/dst_config.json").read_text())
    hs=sum(int(r["epochs"]) for r in tr)
    scores={r["model"]:r for r in means}
    interval=lambda r:f'[{p(r["ci025"])}, {p(r["ci975"])}]'
    line="区间跨零，未能清楚区分二者。" if float(main["ci025"])<=0<=float(main["ci975"]) else (
         "区间低于零，实测动态图在该设定下误差更小。" if float(main["ci975"])<0 else "区间高于零，单位图在该设定下误差更小。")
    body=[f"# {title}的 WDC 历史回放", "",
          f'2023—2024 年共 {main["n"]} 个发布起点。实测动态图的集成三时效平均 RMSE 为 {p(scores[dyn]["rmse_mean3"])} nT，单位图为 {p(scores["gnn_identity"]["rmse_mean3"])} nT。主差为 {p(main["delta_rmse"])} nT，95% 配对区间 {interval(main)} nT。{line}',"",
          "|模型|第 1 小时|第 2 小时|第 3 小时|算术平均|","|---|---:|---:|---:|---:|"]
    for m in MODELS:
        row=scores[m]
        body.append("|"+m+"|"+"|".join(p(row[k]) for k in ("rmse_1h","rmse_2h","rmse_3h","rmse_mean3"))+"|")
    body.extend(["","误差单位均为 nT。按每个起点各模型三个种子等权平均后求分。下表为首列模型减次列模型，负值表示首列误差较小。除主要对照外各项为补充，未校正多重比较。","","|左|右|平均 RMSE 差|95% 区间|","|---|---|---:|---|"])
    for row in pairs:
        body.append(f'|{row["left"]}|{row["right"]}|{p(row["delta_rmse"])}|{interval(row)}|')
    body.extend(["","## 同起点的常规情景参照",""])
    for row in vd:
        if row["model"] in (dyn,"dynamic_minus_identity"):
            label="实测动态图的平均 RMSE" if row["model"]==dyn else "实测减单位图的平均 RMSE 差"
            body.append(f'- {label} 在常规情景下为 {p(row["regular_rmse_or_contrast"])} nT。本情景减常规情景为 {p(row["delta"])} nT，区间 {interval(row)} nT。')
    body.extend(["","各情景独立拟合，输入、残差基点与训练条件的联合改变不能分解为单个物理量的因果贡献。",
                 "","## 首穿预警","","|模型|门槛 nT|命中 / 事件|漏报|虚警 / 报警|同小时迟报|POD|FAR|CSI|距末 1 / 2 / 3 小时|距起点正提前|",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in alerts:
        parts=[r["model"],r["threshold_nT"],r["hits"]+"/"+r["events_all"],r["misses_all"],
               r["false_alarms"]+"/"+r["alerts"],r["late_false_alarms"],p(r["pod_all"]),p(r["far"]),p(r["csi_all"]),
               "/".join(r[f"hits_lead_end_{d}"] for d in (1,2,3)),r["positive_lead_start"]]
        body.append("|"+"|".join(parts)+"|")
    body.append("")
    for r in alerts:
        if r["model"]==dyn:
            body.append(f'- {r["threshold_nT"]} nT 有 {r["events_eligible"]} 个至少有一次发报机会的事件，其中 {r["events_complete"]} 个有三次机会。完全不可评估 {r["events_unforecastable"]} 个。动态图命中相对小时末及起点的平均提前量分别为 {p(r["mean_lead_end_h"])}、{p(r["mean_lead_start_h"])} 小时。')
    if BLIND:
        body.extend(["","regular_dynamic_obs 使用封存的常规动态图，仍读取历史指数，但发报也仅据预测从阴性转为阳性并执行冷却。此判据与有实测门控的试验不同，不能直接横比报警数。"])
    body.extend(["","## 审计","",f'18 次网络拟合共 {hs} 轮，另有两个确定性对照。测试期 17,482 个起点全程同样本，四图同种子初值相同，各 91,387 个参数。训练和反事实条件下输入资格均没有使用未来标签。每次拟合的所有测试起点都经扰动复算，合计 314,676 个网络起点，另核对两项确定性对照和 64 份发报台账。实际预测及预警决定均保持不变。'])
    if BLIND:
        body.extend(["",f'无历史组仅使用训练段 Dst 均值 {p(cfg["stats"]["center"],6)} nT 与总体标准差 {p(cfg["scale_nT"],6)} nT 变换标签。常数基线的相关系数不定义。'])
    body.extend(["","上游台站质控、资料修订和 OMNI 时间处理仍可能带来事后信息。此处只作历史回放，不声称真实业务可用性。"])
    Path("RESULTS.md").write_text("\n".join(body)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
