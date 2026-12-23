#import "design.typ": *
#import "metrics.typ": names,tags
#import "plotstyle.typ": fix
#titleline("S5.1",[相同事件内谁更早，以及虚警的两个分母])
#sub[不能只比较各自命中样本的平均提前量]
把相对目标小时末的提前量记为 $L$。对每场定义 $I$ 为命中，$E$ 为在目标小时起点以前即命中（$L>=2$），二者均取 0 或 1。另记 $T=max(L-1,0)$，漏报的 $T$ 记零。$T$ 计入没有预警机会的损失，衡量在所有事件上平均得到的起点前提前小时数。若只比较各自命中样本的 $L$，一种方法可能只命中容易的事件而显得更早。

#let pair=csv("plots/lead_paired.csv").slice(1)
#let paired(i)={
  let a=pair.find(a=>a.at(0)=="merge24" and int(a.at(1))== -50 and a.at(3)==tags.at(i))
  let s(k)=fix(float(a.at(k)),2,signed:true)
  let interval=[#s(34)，#s(35)]
  assert(int(a.at(5))==int(a.at(6))+int(a.at(7))+int(a.at(8)))
  (names.at(i),a.at(9),a.at(10),a.at(5),a.slice(6,9).join(" / "),s(33),interval)
}
#tabtitle("S5d",[逐场比较动态图与对照在 −50 nT 下的表现，24 小时合并，50 场])
#table(columns:(1.56fr,0.96fr,0.86fr,0.79fr,1.62fr,0.82fr,1.8fr),align:(left,right,right,right,center,right,center),inset:(x:2.8pt,y:5.5pt),
linehead,th[对照],th[仅动态],th[仅对照],th[都中],th[早 / 晚 / 同时],th[$Delta T$],th[95% 区间],linemid,
..(5,6,7,4,3,1,2,0).map(paired).flatten(),lineend)
#note[仅动态、仅对照表示两种预报中只有一方命中的场数。早、晚、同时只看共同命中的场次，以动态图为主语。$Delta T$ 为动态图减对照的 50 场平均净提前时间差（小时）。持续性无共同命中。]

#sub[有限场次与不对称的重采样分布]
在 −50 及 −100 nT 两个阈值下，动态图相对单位图的命中率差分别为 +2.00 和 +23.53 个百分点。两者的 $E$ 与 $T$ 逐场相同。对共同未命中和共同命中的事件不作方向假设，仅对不一致的 1 和 4 对做二侧精确二项检验，得到 $p=1$ 和 $p=0.125$。若事件相关，检验只能用作参照。

按 14 天分成 53 个固定日历块，保持原匹配不变，以事件和警报各自的时间归块，配对重采样 5,000 次（种子 20261223）。两阈值的命中率差区间分别为 0.00 至 6.38 和 5.56 至 45.00 个百分点。后者不跨零的原因是样本中的 4 场不同结果全部指向同一方向，重采样不可能产生反方向的新事件。$Delta T$ 的区间也因此退化为单点零。不能据此宣称总体等效或已经证实命中率提高。

#sub[发出的警报中有多少虚警，平常时刻又有多少被误报]
在 −50 nT 冷却规则下，合资格但未来 3 小时未越线的时刻有 15,070 − 149 = 14,921 个。实际发出虚警的小时除以这些时刻数，得到逐时假阳性率 FPR，动态图为 6/14,921（0.040%），单位图为 3/14,921（0.020%）。冷却中未发报的合资格时刻也计入分母。以发出的警报为分母，虚警比 FAR 则为 6/39（15.4%）和 3/35（8.6%）。

#let src=csv("plots/lead_summary.csv").slice(1).filter(r=>r.at(2)=="gnn_dynamic_obs")
#let mrow(r)={
  let h(k,scale)={
    let f(j)=fix(float(r.at(j))*scale,if scale==100 {1}else{2})
    [#f(k)（#f(k+1), #f(k+2)）]
  }
  (if r.first()=="merge24"{[合并]}else{[冷却]},r.at(1).replace("-","−"),h(19,100),h(23,100),h(27,1),h(35,100))
}
#tabtitle("S5e",[实测动态图预警的点估计和 14 天日历块 95% 区间])
#block[
#show table: set text(size:8.7pt)
#table(columns:(0.58fr,0.58fr,1.48fr,1.42fr,1.47fr,1.43fr),align:(left,right,center,center,center,center),inset:(x:1.9pt,y:5pt),
linehead,th[规则],th[nT],th[命中率 %],th[早报率 %],th[平均 $T$（h）],th[虚警比 %],linemid,
..src.map(mrow).flatten(),lineend)
]
#note[早报率用早于目标起点的命中数除以全部事件数。合并规则下的 33 场命中使 $L$ 的条件均值为 1.36 h，但按全部 50 场计，起点前的平均可用时间只有 $(8+2 times 2)/50=0.24$ h。两项平均值的分母和时间原点均不同。]
