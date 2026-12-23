#import "design.typ": *
#import "metrics.typ": *
#import "plotstyle.typ": fix
#titleline("S4.1",[RMSE 之差对时间抽样方式的敏感性])
#let paired=csv("plots/bootstrap_paired_ci.csv").slice(1).filter(a=>a.at(1)=="seed_ensemble").map(a=>(a.at(0),..a.slice(2)))
#let removed=csv("plots/bootstrap_ex_may2024.csv").slice(1)
#let cal=csv("plots/calendar_ci.csv").slice(1)
#let s(x)=fix(float(x),4,signed:true)
#let intv(a,k)=[#s(a.at(k))，#s(a.at(k+1))]
#let matchrow(i,exc:false)={
  let tag=tags.at(i)
  let v=if exc {removed} else {paired}
  v.find(a=>a.at(0)=="gnn_dynamic_obs_vs_"+tag and a.at(1)=="mean3")
}
#let compar(i)={
  let a=matchrow(i)
  let x=matchrow(i,exc:true)
  (names.at(i),s(a.at(8)),intv(a,9),s(x.at(8)),intv(x,9))
}
#tabtitle("S4d",[实测动态图减对照的 $Delta R$ 与 48 行环形块 95% 区间，单位为 nT])
#table(columns:(1.32fr,0.78fr,1.72fr,0.83fr,1.72fr),align:(left,right,center,right,center),inset:(x:2.2pt,y:3.58pt),
linehead,th[参照],th[全期差],th[全期区间],th[去主暴差],th[去主暴区间],linemid,
..range(8).map(i=>compar(i)).flatten(),lineend)
#note[每次重复有放回地选取 $ceil(N/48)$ 个块起点，末块不截尾。全期 365 块共 17,520 行，去主暴后 362 块共 17,376 行。去主暴后相邻行可跨越缺口。环形法还允许样本末端接回首端。]

#let long(i,exc)={
  let tag=tags.at(i)
  let f=cal.filter(a=>a.at(10)==tag and (a.at(0)=="full")== (not exc))
  assert(f.map(a=>a.at(1))==("7","14"))
  assert(calc.abs(float(matchrow(i,exc:exc).at(8))-float(f.at(0).at(13))) < 0.00001)
  (if exc {[去主暴]} else {[全期]},names.at(i),intv(f.at(0),14),intv(f.at(1),14))
}
#tabtitle("S4e",[固定日历块对同一差值的事后复核。95% 区间，单位为 nT])
#table(columns:(0.74fr,1.23fr,1.77fr,1.77fr),align:(left,left,center,center),inset:(x:3pt,y:3.5pt),
linehead,th[样本],th[参照],th[每块 7 天],th[每块 14 天],linemid,
..(5,6,7,4).map(i=>long(i,false)).flatten(),linemid,
..(5,6,7,4).map(i=>long(i,true)).flatten(),lineend)
#note[以 2023 年 1 月 1 日 00 UTC 为第一个区间起点。时间轴依次分成 105 或 53 个互不重叠的块。未评分的小时保留位置、权重置零。整块有放回抽取 5,000 次，不跨未观测缺口拼接。两种方案随机数种子均为 20261223。]

#sub[如何解读这些区间]
每次重采样在全部模型、全部时效使用相同的时刻和重复次数。先汇总平方误差再计算各时效 RMSE，随后取三时效均值和模型间差值。单位图比较只有全期 14 天块的上界略低于零，地理图比较方向较稳定，置换图及无图 GRU 的比较均跨零。区间没有同时控制多重比较，亦未包含数据修订或重复训练带来的不确定性。

#sub[为何差值区间远窄于单项区间]
在相同的 48 小时环形块中，动态图的 $R$ 区间为 5.677 至 7.821 nT，单位图为 5.678 至 7.858 nT。抽到更多强扰动小时，往往同时抬高两条曲线的误差。先在每个样本内相减，再取分位数，就保留了这种协方差。不能将两组区间的端点直接相减，也不能仅凭两个单项区间交叠来检验差异。

#let tail=csv("plots/increments.csv").slice(1)
#let trow(i)={
 let t=tail.filter(r=>r.first()==tags.at(i))
 let f(j,p)=t.map(r=>fix(float(r.at(j))*p,if p>1 {1}else{2},signed:j==10))
 (names.at(i),..f(9,1),..f(10,1),..f(11,100)).map(a=>tablefit(i,a))
}
#tabtitle("S4f",[强扰动小时的误差与对全期误差的贡献。分层定义同表 S4c])
#block[
#show table: set text(size:8.85pt)
#table(columns:(1.68fr,..(1fr,)*9),inset:(x:1.3pt,y:3.6pt),align:(left,..(right,)*9),
linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),..([MAE（nT）],[平均偏差（nT）],[平方误差占比 %]).map(t=>table.cell(colspan:3,align:center,th(t))),linemid,
..(th[1 h],th[2 h],th[3 h])*3,linemid,..range(9).map(trow).flatten(),lineend)
]
#note[正偏差表示预报较实测偏高。右侧各列将 198 个强扰动小时的平方误差之和除以对应模型和时效全部 17,482 个起点的平方误差之和。按实测目标筛选会改变误差分布。此表仅为事后诊断，不提供可实时选择模型的策略。]
