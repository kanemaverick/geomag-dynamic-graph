#import "design.typ": *
#import "metrics.typ": pc
#import "plotstyle.typ": fix
#titleline("S6",[四种单指标报警规则与嵌套概率模型])
#sub[稀有的大幅变化对首次越线有多大指示作用]
用训练段 80,430 个合资格时刻分别取第 99 百分位，采用线性分位数插值，达到或超过即触发。密度突增 $J$ 及残差突增的阈值分别为 5.345 和 2.896 个百分点。后者是在每个时刻回归去掉常数和 $cos lambda$ 项以后，再构图并作一阶差分。直接使用边密度的阈值为 27.302%。作为振幅对照，先计算各站 12 小时内有效 $Delta H$ 的总体标准差，再取全站中位数，阈值为 13.526 nT。四项分别发报，不相互组合。

#let jumps=csv("plots/jumps.csv").slice(1)
#let jline(k)={
  let a=jumps.at(k)
  let q=("密度突增","密度水平","残差突增","振幅").at(calc.rem(k,4))
  let leads=a.slice(13,16).join(" / ")
  let tag=if k < 4 {"验证"}else{"测试"}
  (tag,q,a.at(6),a.at(7),a.at(9),pc(a.at(7),a.at(5)),pc(a.at(9),a.at(6)),fix(float(a.at(12)),3),leads)
}
#tabtitle("S6a",[−50 nT 的逐时预警。按 24 小时风险集和 3 小时冷却规则评分])
#table(columns:(0.69fr,1.3fr,0.77fr,0.74fr,0.75fr,0.79fr,0.85fr,0.83fr,1.28fr),align:(left,left,right,right,right,right,right,right,center),inset:(x:2.6pt,y:5.75pt),
linehead,th[时期],th[指标],th[发报],th[命中],th[虚警],th[POD],th[FAR],th[CSI],th[1 / 2 / 3 h],linemid,
..range(4).map(jline).flatten(),linemid,..range(4,8).map(jline).flatten(),lineend)
#note[验证段 7,976 个合资格小时、21 次越线，测试段 15,070 个合资格小时、50 次越线。POD 与 FAR 以 % 计。末列为相对目标小时末的命中次数分布。训练阈值相同分位不保证在测试期发出相同数量的警报。]

#sub[同一过程内出现的强扰动不等于一次新事件]
测试段共 1,006 个小时的 Dst 不高于 −50 nT，其中只有 50 个小时是经过 24 小时阈上期后的首次越线。由于 2024 年 10 月 10 日那场事件在提前 3 小时处的历史不满足资格，未来三个小时含事件的可发报窗口为 149 个。若直接把每个强扰动小时当正例，问题就变成识别扰动是否持续。

#tabtitle("S6b",[事后比较。三小时内最大单步密度增量出现在哪个时刻])
#let peaks=csv("plots/peak_timing.csv").slice(1)
#let nm=("验证期越线","测试期全部越线","测试期配对越线","配对平静时刻","配对风险时刻")
#table(columns:(1.85fr,0.72fr,0.75fr,0.75fr,0.75fr),align:(left,right,right,right,right),inset:(x:4pt,y:4.95pt),
linehead,th[样本],th[总数],th[−3 h],th[−2 h],th[−1 h],linemid,
..peaks.enumerate().map(((i,a))=>(nm.at(i),..a.slice(1))).flatten(),lineend)
#note[按事件或对照小时末对齐，增量保留符号，若并列则取最早的时刻。峰位计数包含未达到报警阈值的样本。图 3a 的两种峰值差共用事件索引，有放回抽取 49 个配对，重复 10,000 次，随机数种子 20261223。]

#let jie=csv("plots/jump_events.csv").slice(1).filter(r=>r.first()=="test_2023_2024")
#let ge=csv("plots/lead_events.csv").slice(1).filter(r=>r.first()=="cooldown3" and r.at(1)=="-50")
#assert(jie.len()==50 and ge.len()==50)
#let ll(a)=if a==""{0}else{int(a)}
#let pair=jie.map(r=>{
 let t=ge.filter(a=>a.at(4)==r.at(4))
 assert(t.len()==1 and t.first().at(3)==r.at(3))
 (ll(r.at(16)),ll(t.first().at(6)))
})
#let tc(i)={
 let row=pair.filter(v=>v.first()==i)
 (("突增漏报","突增领先 1 h","突增领先 2 h","突增领先 3 h").at(i),
 ..range(4).map(k=>str(row.filter(p=>p.last()==k).len())),str(row.len()))
}
#tabtitle("S6c",[50 场首次越线中两种判据的逐场配对，提前量以越线小时末为基准])
#table(columns:(1.44fr,1.1fr,1.1fr,1.1fr,1.1fr,0.68fr),align:(left,..(right,)*5),inset:(x:2.3pt,y:3.5pt),
linehead,th[单一规则],th[图模型漏报],th[图模型 1 h],th[图模型 2 h],th[图模型 3 h],th[合计],linemid,
..range(4).map(tc).flatten(),linemid,[合计],..range(4).map(i=>str(pair.filter(p=>p.last()==i).len())),[50],lineend)
#note[同为 −50 nT、24 小时风险限制及 3 小时冷却。图模型指实测动态图，列为其提前量。用 UTC 越线小时末连接两张事件表。此表在看到两组结果之后追加。]

两者同时命中 10 场，6 场同一时刻发报，另 4 场突增早 1 小时，其中包括 2024 年 5 月 10 日。只有突增命中的一场为 2024 年 10 月 10 日 18 时。突增与图模型各有 117 和 6 次虚警。两列事件清单的并集不等于联合发报策略的表现，合并触发会改变后续冷却时刻。
