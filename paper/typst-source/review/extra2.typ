#import "design.typ": *
#import "metrics.typ": tags,names
#import "plotstyle.typ": fix
#titleline("11.2",[2025 年跨年回放和边符号对照])
#sub[稀疏站网的可报时段]
2025 年的 15 个有资料站中，只有 LRV 的绝对磁纬达到 60°。全年 129,590 个站时三分量完整，占固定 68 站的 21.76%，占 15 个有档站的 98.62%。因而观测的空间分布改变尤其明显。原站名单上暂无定值资料不代表仪器停运。2025 年最小 Dst 为 −217 nT，实测动态图 1、2、3 小时的 RMSE 为 4.17、6.82、8.74 nT。虽然平均误差低于前两年的屏蔽组，但不同年份的驱动和扰动强度也不同。

只看 2025 年本身，能确认 32 次 −50 nT 和 6 次 −100 nT 首次越线。加查 2024 年最后 24 小时的观测，只用于确认真实事件，两类各新增一次，时间分别为 1 月 1 日 10 时和 13 时。两次均早于第一个合格预报起点 1 月 3 日 12 时。为避免把隔离时段的漏报隐藏在评分之外，表 11 分列全部事件和可预报事件。

#let ws=csv("plots/ext_warning_summary.csv").slice(1).filter(r=>r.at(1)=="gnn_dynamic_obs" and r.at(2)=="ensemble" and r.at(4)=="pre_upto_3h")
#let row(w)={
 let index=("full_2324","masked_2324","year_2025").position(s=>s==w.first())
 let c=("原网","留 15 站","2025 年").at(index)
 let h=w.at(10)
 let e=w.at(14)
 let n=w.at(11)
 let f=w.at(8)
 let b=w.at(7)
 let lead=w.slice(23,26).join(" / ")
 (c,fix(float(w.at(3)),0),h+" / "+n,h+" / "+e,f+" / "+b,fix(float(w.at(9))*100,1),lead)
}
#tabtitle(11,[实测动态图的事件检出和虚警，按 24 小时合并后的报警计])
#table(columns:(1.1fr,0.86fr,1.32fr,1.32fr,1.32fr,0.90fr,1.28fr),inset:(x:2.6pt,y:4.9pt),align:(left,right,right,right,right,right,right),
linehead,th[时期或站网],th[阈值],th[命中 / 全部],th[命中 / 可报],th[虚警 / 报警],th[FAR %],th[1 / 2 / 3 h],linemid,
..ws.filter(r=>r.at(3)=="-50").map(row).flatten(),linemid,..ws.filter(r=>r.at(3)=="-100").map(row).flatten(),lineend)
#note[阈值为 nT。末列为按目标小时结束时刻计算的提前小时数分布。2025 年 −100 nT 的报警仅 3 次，不能由此推断该规则能够稳定避免虚警。]

在 −50 nT 阈值下，2025 年 15 次命中仅 2 次早于越线小时起点。若限于过去 24 小时未越线的风险时段，改为按 3 小时冷却发报，则同年 17 次报警中有 15 次命中。两种规则对虚警数的影响大于对命中数的影响。比较预警性能时需要同时交代报警如何合并、分母和时间参照。

#sub[11.3　负相关边包含可用的极性信息吗？]
在图 8 的第二幅快照中，低纬 20 站的末小时增量均为正，而 9 个高纬站中有 8 个为负（图 S2）。我们因而探索加入强负相关边。两个新模型都保留 $|r_(i j)|>=0.7$ 的站对，分别用 $r_(i j)$ 和 $|r_(i j)|$ 加权。加有效自环后均以绝对权重之和作为度，保持相同的边集、绝对权重和参数量，分别训练。区别在于负相关邻居的消息是相减还是相加。

2025 年有 4,639 个发布时刻至少存在一条强负边。图 19b 中带符号减绝对值的三个情景的平均 RMSE 之差的绝对值均不足 0.015 nT，区间均覆盖零。2025 年实测正边图减置换图为 +0.022 nT（0.003 至 0.041），方向不利于实测图。这个附加比较未经多重校正。保留负边的符号未带来一致改善，不能据此否定不同纬度电流系统的反向响应。

#let comparisons=csv("plots/ext_bootstrap.csv").slice(1)
#let rc(n) = {
  let acase=("full_2324","masked_2324","year_2025").at(n)
  let ss(k)={
   let t=comparisons.find(r=>r.first()==k and r.at(1)==acase and r.at(5)=="mean3")
   let d(h)=fix(float(t.at(h)),4,signed:true)
   (d(8),[#d(9) 至 #d(10)])
  }
  (("原网","留 15 站","2025 年").at(n),..ss("primary"),..ss("mechanism"))
}
#tabtitle(12,[站对选择和权重符号的独立比较。各格为平均 RMSE 的差或其 95% 区间，单位为 nT])
#table(columns:(0.92fr,0.81fr,1.65fr,0.81fr,1.65fr),align:(left,right,center,right,center),inset:(x:2pt,y:4.8pt),
linehead,[],table.cell(colspan:2,align:center,th[实测动态图减单位图]),table.cell(colspan:2,align:center,th[带符号图减绝对值图]),table.hline(start:1,end:3,stroke:0.45pt+hair),table.hline(start:3,end:5,stroke:0.45pt+hair),
th[情景],..(th[差值],th[区间])*2,linemid,..range(3).map(rc).flatten(),lineend)
#note[两列差值分别隔离正边消息与负边符号。三种情景均复用训练期权重，以年份分层和移动块估计区间，详见补充材料 S9.3。第一行左侧的估计与图 5 共用预测，抽样规则不同。]
