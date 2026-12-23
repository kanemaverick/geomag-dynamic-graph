#import "design.typ": *
#import "metrics.typ": *
#import "plotstyle.typ": fix
#titleline("S4",[逐时效误差、独立训练与分年检验])
#let b(i) = {
  let a=nums.at(i)
  assert(a.at(0)==tags.at(i))
  (names.at(i),..(6,7,8,10,11,12).map(k=>fix(float(a.at(k)),if k < 10 {3} else {4}))).map(v=>tablefit(i,v))
}
#tabtitle("S4a",[均值集成的逐时效绝对误差（nT）与 Pearson 相关系数])
#table(columns:(1.65fr,1fr,1fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right,right,right),fill:shades,inset:(x:3pt,y:4.15pt),
linehead,th[模型],th[MAE₁],th[MAE₂],th[MAE₃],th[$r_1$],th[$r_2$],th[$r_3$],linemid,
..range(9).map(b).flatten(), lineend)
#note[下标为预报时效（小时）。先在同一起点、同一时效对三个预测取均值，再评分。即使从不发出首次越线警报，持续性预报也有很高的相关系数。]

#let seeds=csv("plots/metrics_per_seed.csv").slice(1)
#let years=csv("plots/metrics_by_year_2023_2024.csv").slice(1)
#let exc=csv("plots/metrics_ex_may2024.csv").slice(1)
#let by(i) = {
  let tag=tags.at(i)
  let r=seeds.filter(a=>a.at(0)==tag)
  assert(r.map(a=>a.at(1))==("42","123","456"))
  let y=years.filter(a=>a.at(1)==tag)
  assert(y.map(a=>a.at(0))==("2023","2024"))
  let z=exc.find(a=>a.at(0)==tag)
  let single=r.map(a=>if i < 3 {"—"} else {fix(float(a.at(10)),3)})
  (names.at(i),..single,fix(float(nums.at(i).at(5)),3),..y.map(a=>fix(float(a.at(15)),3)),fix(float(z.at(14)),3)).map(v=>tablefit(i,v))
}
#tabtitle("S4b",[三时效平均 RMSE。按种子单独评分和按时段集成评分，单位为 nT])
#table(columns:(1.71fr,0.86fr,0.86fr,0.86fr,0.86fr,0.86fr,0.86fr,1fr),align:(left,right,right,right,right,right,right,right),fill:shades,inset:(x:2.8pt,y:4.2pt),
linehead,th[模型],th[种子 42],th[123],th[456],th[全期],th[2023],th[2024],th[去主暴],linemid,
..range(9).map(by).flatten(),lineend)
#note[确定性基线的种子列留空。按输入区间起点所在年分组，分别为 8,701、8,781 行。去主暴列删除与 2024 年 5 月 9—14 日相交的 147 行，保留 17,335 行。全期 $R$ 非分年 $R$ 的简单平均。]

#sub[模型是否依赖某次初始化]
动态图单种子 $R$ 分别为 6.671、6.659、6.637 nT，平均 6.656 nT。对同种子单位图的差依次约为 +0.015、+0.009、−0.120 nT。第三次训练对两者差异的方向影响较大。相比之下，三次训练在验证年分别于第 7、6、12 轮达到最低误差。早停轮次依赖验证集，不对测试误差择优选种子。

两年平均误差的差异同时包含上游驱动强度、磁暴次数和台站覆盖的变化。为单独检查减少可用站数的影响，追加实验保持 2023—2024 年真实目标与预报起点固定，只改变站点可用性。

#let inc=csv("plots/increments.csv").slice(1)
#let inrow(i)={
 let s=inc.filter(r=>r.first()==tags.at(i))
 assert(s.len()==3 and s.all(r=>r.at(2)=="17482" and r.at(7)=="198"))
 assert(s.enumerate().all(x=>calc.abs(float(x.last().at(8))-float(nums.at(i).at(15+x.first()))) < 1e-4))
 (names.at(i),..s.map(r=>if r.at(3)=="NA"{"—"}else{fix(float(r.at(3)),3)}),..s.map(r=>fix(float(r.at(8)),2))).map(t=>tablefit(i,t))
}
#tabtitle("S4c",[未来增量的相关系数和强扰动小时的 RMSE。后者按实测目标分层，单位为 nT])
#table(columns:(1.6fr,..(1fr,)*6),align:(left,..(right,)*6),fill:(i,j)=>if j==10{rgb("#eaf3f1")}else{none},inset:(x:2.7pt,y:3.65pt),
linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),table.cell(colspan:3,align:center,th[全样本增量相关]),table.cell(colspan:3,align:center,th[目标 Dst ≤ −100 nT]),linemid,..(th[1 h],th[2 h],th[3 h])*2,linemid,
..range(9).map(inrow).flatten(),lineend)
#note[在预报值和目标值中都减去发布时已知的 Dst，再计算相关系数。持续性的预测增量恒为零，其相关系数无定义。右侧三个时效各有 198 个目标小时。同一场事件的多个小时高度相关，不能视为 198 场独立磁暴。]
