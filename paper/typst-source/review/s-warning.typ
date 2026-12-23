#import "design.typ": *
#import "metrics.typ": *
#import "plotstyle.typ": fix
#titleline("S5",[强磁暴警报与可在线执行的冷却规则])
#sub[两种不同的发报规则]
主规则允许事后合并。若相邻触发不断相接，整组可能超过 24 小时。回看整组后确定它是否有一次合格触发，因而主规则适合作为事件评分约定。第二种规则要求包含当前小时在内的过去 24 个 Dst 都高于阈值。每次发报后跳过两个小时，从第 3 小时起允许新警报。按发报次序一对一匹配未来 1 至 3 小时内的越线。此规则可逐步执行，但档案仍假定即时可用。

#tabtitle("S5a",[达到 −100 nT 的 17 场事件。24 小时链式合并])
#warnfull(-100)
#note[表头同正文表 5。持续性从阈值上方出发不可能预报越线，故报警数为零、FAR 无定义。最后一列按验证小时末计。]

#let cc(i,q)={
  let a=wc(i,q)
  assert(int(a.at(9))==int(a.at(7))+int(a.at(10)))
  (a.at(5),a.at(7),a.at(10),pc(a.at(10),a.at(9)),str(int(a.at(17))+int(a.at(18))))
}
#let both(i)=(names.at(i),..cc(i,-50),..cc(i,-100)).map(v=>tablefit(i,v))
#tabtitle("S5b",[限定风险集并采用固定冷却。虚警比以 % 计，其他列为次数])
#table(columns:(1.55fr,0.7fr,0.7fr,0.7fr,0.75fr,0.7fr,0.7fr,0.7fr,0.7fr,0.75fr,0.7fr),
align:(left,..(right,)*10),inset:(x:2.2pt,y:3.85pt),fill:(i,j)=>if j==10 {rgb("#eaf3f1")} else {none},
linehead,[],table.cell(colspan:5,align:center,th[−50 nT　50 场]),table.cell(colspan:5,align:center,th[−100 nT　17 场]),
linemid,th[模型],..(th[触发],th[命中],th[虚警],th[FAR],th[早报])*2,linemid,
..range(9).map(both).flatten(),lineend)
#note[触发为冷却前次数，实际报警数等于命中加虚警。两个阈值分别有 15,070 和 16,864 个符合资格的起点。早报仅计越线小时开始前已收到警报的事件，即相对小时末提前 2 或 3 小时。]

#sub[资料到达延迟的影响]
主规则下，实测动态图的 −50 nT 命中警报在越线小时末之前平均 1.36 小时发出。若固定原有预测和匹配关系，只将警报送达延后 1 小时，能早于越线小时末到达的只剩 10 场，能早于该小时开始的只剩 2 场。这是提前量的简单换算。真实数据流的延迟可能因站点和时刻而异，还会改变图结构及模型输出。

#tabtitle("S5c",[用一次实际发布说明时效。2024 年 5 月 10 日，实测动态图，单位为 nT])
#let pp=csv("plots/may_forecast.csv").slice(1).filter(r=>r.at(0)=="gnn_dynamic_obs")
#let rnum(d,h)=float(pp.find(r=>r.at(1)=="2024-05-10T"+str(d)).at(h))
#let fr(t)=(str(t)+" 时",str(int(rnum(t,2))),..range(1,4).map(h=>fix(rnum(t+h,2+h),1,signed:true)),..range(1,4).map(h=>str(int(rnum(t+h,2)))))
#table(columns:(1.15fr,0.96fr,..(1fr,)*6),align:(left,..(right,)*7),inset:(x:2pt,y:3.4pt),
linehead,th[发布末时],th[当时 Dst],..([在该次发布时作出的预报],[后验实测]).map(v=>table.cell(colspan:3,align:center,th(v))),linemid,
[],[],..(th[+1 h],th[+2 h],th[+3 h])*2,linemid,
..(17,18,19).map(fr).flatten(),lineend)
#note[表中每一行固定发布时刻，沿行比较三个未来小时。图 9 固定验证时刻，三条曲线来自不同发布时刻。19 时首次预报将越过 −50 nT，却未预报将越过 −100 nT。输入推迟与警报送达推迟是两种问题，前者另见 S9.4。]
