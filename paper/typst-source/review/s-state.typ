#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S9.6",[越线状态与均方误差的来源])
#sub[全期误差来自哪些预报时刻？]
对已有归档预测作事后诊断。把过去 24 小时内有越线记录的起点记为 A，该组可能包括已经恢复的阶段。其余起点有发报资格，按随后 3 小时内无首穿或有首穿分为 B、C。每个起点的三个预报归到同一组。A 由当时的历史记录决定，B、C 使用未来观测。B 只表示近期没有越线，并不要求地磁活动平静。

令 $e_(m,t,h)$ 为模型 $m$ 的集成预测减观测，$N$ 为本组资料的全部起点数。定义各层对全期均方误差改善的贡献
$ G_s = 1/(3N) sum_(t in s) sum_(h=1)^3 (e_("单位",t,h)^2-e_("动态",t,h)^2), quad s in {A,B,C}. $
正值表示动态图减少了平方误差，三个 $G_s$ 之和等于全部预报值的均方误差之差。各层 $R$ 取分时效 RMSE 的算术平均，其差不能相加。区间在各资料原始时间轴上用 7 日块配对自举 5,000 次。
#let polar=csv("plots/state_contrasts.csv").slice(1)
#let whole=csv("plots/state2_contrasts.csv").slice(1)
#let group(q)={
  let data=if q==0{whole}else{polar}
  let tar=if q==2{"ae"}else{"dst"}
  let digits=if q==2{2}else{3}
  let s(j,d,sig:false)=fix(float(j),d,signed:sig)
  let pick(k)=data.find(v=>v.at(0)==tar and v.at(1)==k and v.at(8)=="gnn_identity")
  let orig=pick("all")
  let a=("A","B","C").map(k=>pick(k))
  assert(a.map(v=>int(v.at(2))).sum()==int(orig.at(2)))
  assert(calc.abs(a.map(v=>float(v.at(16))).sum()-float(orig.at(16))) < 1e-5)
  let alllabel=("全球 Dst","极区 Dst","极区 AE").at(q)
  (a+(orig,)).map(r=>{
    let flag=if r.at(1)=="all"{"全期"}else{r.at(1)}
    (alllabel,flag,r.at(2),s(r.at(10),digits),s(r.at(11),digits),s(r.at(12),if q==1{4}else{digits},sig:true),s(r.at(13),digits,sig:true)+" 至 "+s(r.at(14),digits,sig:true),s(r.at(16),digits,sig:true))
  }).flatten()
}
#tabtitle("S9.6a",[分组后的平均 RMSE 与误差贡献。除 $G_s$ 为 nT²、起点为个数外，单位均为 nT])
#table(columns:(1.11fr,0.54fr,0.68fr,0.82fr,0.82fr,0.85fr,1.87fr,0.8fr),align:(left,center,..(right,)*6),inset:(x:2pt,y:3.65pt),linehead,
th[站网与目标],th[组别],th[起点],th[动态],th[单位],th[$Delta R$],th[差的 95% 区间],th[$G_s$],linemid,
..group(0),linemid,..group(1),linemid,..group(2),lineend)
#note[全球指 WDC 2023—2024 年，极区指 BAS 2006—2008 年。Dst、AE 阈值各为 −50、500 nT。$Delta R$ 是动态图减单位图，负值有利于动态图，与 $G_s$ 的符号约定相反。]

#sub[两组资料在临近首穿时的差异]
极区 AE 的 C 层只有 534 个起点，占全部起点的 2.03%。在这一层，动态图减静态 QD 图为 +4.84 nT（95% 区间 +3.91 至 +5.86），减置换图为 +4.79 nT（+3.95 至 +5.64）。对照单位图时，A、B 层分别贡献全期均方误差改善的 44.1% 和 81.1%，C 层抵消 25.2%。该比例只描述总体差值的点估计，不表示临近首穿的代价可以忽略。

全球 Dst 的情况相反。149 个临近首穿的起点上，动态图相对单位图低 0.450 nT，相对置换图低 0.230 nT（差的区间 −0.418 至 −0.095），与地理图的差为 +0.081 nT（−0.059 至 +0.213）。在其余 14,921 个合格起点上，动态图比单位图高 0.022 nT。分层方向可以与整体不同。

#sub[为什么要用同一批起点？]
各组始终保留共同的预报时刻，包括没有预警和因前一条警报处于冷却期的时刻。若只在模型实际发出警报后比较误差，各模型会选到不同的事件。用原始历史定义合格，再按未来观测分层，可以把样本固定。由于 24 小时首穿条件，同一个起点的未来三小时不可能包含两次同阈值首穿。

图 13 的横轴表示连续预报分数，表 8 的早报列要求单次预报跨过阈值。即便预报从偏弱的一侧更接近实测，只要没有跨线，命中计数便不变。对 28 次极区 Dst 首穿，动态图和单位图共同早报 4 次，仅动态图早报 1 次，仅单位图早报 2 次，余 21 次均未提前。
