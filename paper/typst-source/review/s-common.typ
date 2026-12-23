#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S9.8",[在相同触发规则下比较不同的 Dst 可用条件])
#sub[发报只看预测]
按表 5 的规则，已在门槛下的真实 Dst 可以阻止一次不必要的发报。如果不提供实测 Dst，这个条件就无法判断。因此，另将第 11.5 节的转阳规则用于全部情景。每小时按未来三个预测中有无达线值构造标志，只在标志由 0 变成 1 且此前两小时没有发报时触发。各模型仍使用各自的输入，发报环节都不读当前指数。最初状态取 0。已发生越线后又报出的警报不能追认作命中。

#let alerts=csv("plots/common_alerts.csv").slice(1)
#let graphs=csv("plots/common_graph.csv").slice(1)
#let id=("gnn_identity","gnn_static_geo","gnn_dynamic_perm","gnn_dynamic_obs")
#let scen=("regular","latency","blind").slice(0,graphs.len())
#let scheme=("常规","延迟 1 h","无历史")
#assert(alerts.len()==graphs.len()*8)
#let alertrow(i,k)={
 let details(t)={
  let row=alerts.find(r=>r.first()==scen.at(i) and r.at(1)==id.at(k) and int(r.at(2))==t)
  let (n,count,h,f,h1,h2,h3,e)=row.slice(3).map(int)
  assert(n==if t== -50{50}else{17})
  assert(count==h+f and h1+h2+h3==h and h2+h3==e)
  (str(count),str(h),str(f),str(e),if count==0{"—"}else{fix(100*f/count,1)})
 }
 let out=(if k==0{scheme.at(i)}else{""},("单位图","地理图","置换图","实测动态图").at(k),..details(-50),..details(-100))
 out.map(v=>if k==3 {text(fill:teal,weight:"bold",v)}else{v})
}
#tabtitle("S9.8a",[只看预测转阳的首穿警报。每一组的阈值与验证事件相同])
#{
 show table: set text(size:9.1pt)
 let heads=(th[报],th[中],th[虚],th[早],th[FAR])
 table(columns:(1.06fr,1.57fr,..(0.60fr,0.54fr,0.58fr,0.54fr,0.75fr)*2),align:(left,left,..(right,)*10),inset:(x:2.0pt,y:4.05pt),
 linehead,table.cell(rowspan:2,align:left+horizon,th[条件]),table.cell(rowspan:2,align:left+horizon,th[邻接矩阵]),
 table.cell(colspan:5,align:center,th[−50 nT，共 50 场]),table.cell(colspan:5,align:center,th[−100 nT，共 17 场]),linemid,
 ..heads*2,linemid,
 ..range(scen.len()).map(i=>(..if i > 0{(linemid,)}else{()},..range(4).map(k=>alertrow(i,k)).flatten())).flatten(),lineend)
}
#note[报、中、虚、早指警报、命中、虚警和早于目标小时开始的命中次数。FAR 为全部警报中的虚警百分比。逐时起点共 17,482 个。表中计数只采用种子集成后的预报。]

#sub[相同的预报可以产生不同的警报]
常规动态图在 −50 nT 门槛下，由表 5 的 46 报、33 中变为 101 报、32 中。早于目标小时开始的命中从 10 次变为 9 次。原来的组内较晚触发可以匹配事件，转阳规则却只承认连续阳性的第一次。反复跨过门槛时，失去实测状态筛选还会产生大量虚警。删去不同规则下的虚警再比较命中数会夸大预报价值。

#let comp(i)={
 let r=graphs.at(i)
 assert(r.first()==scen.at(i) and r.at(1)=="17482" and r.at(2)=="105")
 let d(n)=if r.at(n)=="NA"{"—"}else{fix(float(r.at(n)),4,signed:true)}
 let ci(n)=if d(n)=="—"{[—]}else{[#d(n) 至 #d(n+1)]}
 (scheme.at(i),d(5),ci(6),d(8),ci(9))
}
#tabtitle("S9.8b",[同一批原始日历块下的平均 RMSE 差及差值的变化，单位为 nT])
#table(columns:(0.80fr,1.00fr,1.48fr,1.13fr,1.48fr),align:(left,right,center,right,center),inset:(x:2pt,y:4.5pt),linehead,
th[条件],th[动态减单位],th[95% 区间],th[减常规的变化],th[95% 区间],linemid,
..range(scen.len()).map(comp).flatten(),lineend)
#note[每次同时抽取 105 个七日块并重算各自的分时效 RMSE。求三个时效的均值，再求两模型的差，最后求相对常规情景的差值变化。区间取 5,000 次配对抽样的百分位数。]

#sub[移除一座可能同源的台站]
对 S1 所述的 Alibag 站作事后屏蔽。冻结常规动态图的三组权重、标准化量和历史 Dst，在构造特征前移除该站的三分量，重新计算网络。两次都在相同 CPU 重放。按输入小时起点分年，2023 年 8,701 个窗口中，该站始终有效。移除后 $R$ 从 5.683052 变为 5.683255 nT，差 +0.000203 nT（7 日块 95% 区间 −0.001358 至 +0.001878）。平均绝对预测改变量 0.0155 nT，最大 1.181 nT。

2024 年只有元旦 01、02 时的两次发布仍能用上前一年的足量差分，另 8,779 个起点的预测不变。按表 5 的 24 小时合并规则，全期 50 场的命中与提前量逐场相同。该站对这组冻结模型的平均影响很小，不能由此推定训练时移除该站会有相同结果，也不能证明资料来源独立。详见 #raw("audit/ABG.md")。


