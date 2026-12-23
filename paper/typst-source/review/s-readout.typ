#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S7.1",[在相近扰动下，极光带是否仍有额外权重？])
#sub[对照活动与可见台站是两种不同的混杂因素]
图 10 中的平静对照同时改变了地磁活动水平和有效站表。这里保留原先的 49 组事件及对应的平静时刻，另取第 3 节使用的 49 个风险对照，三组各取前 1、2 小时。将 294 个时刻按同一组模型权重在 CPU 上重放，比较 3 个区域。所有结果均为读出层权重的事后分析。

对给定的事件和时距，设三组有效站的交集为 $C$。除了逐时使用原站集外，再在共同站上计算
$ U_(G)^(C)(t)=frac(sum_(i in G ∩ C) alpha_(i)(t),sum_(j in C) alpha_(j)(t))-frac(|G ∩ C|,|C|). $
这里 $alpha_i$ 是三种子平均权重。原站集上的信息传递保持不变。只在最后一步对相同的站码重算份额，所以不能消除未进入交集的邻站对节点隐状态的影响。磁地方时仍由各时刻决定，同一站可以改变日夜归属。

#let sizes=csv("plots/readout_availability.csv").slice(1)
#let countrow(k)={
 let r=sizes.at(k)
 (("事件","平静","风险","交集").at(if k==6{3}else{k}),r.at(1),fix(float(r.at(2)),2),r.at(3),..r.slice(4,7).map(t=>fix(float(t),2)),r.at(7))
}
#tabtitle("S7d",[98 个事件与时距组合的有效站数。交集在每个组合内分别求取])
#table(columns:(1.2fr,..(1fr,)*7),align:(left,..(right,)*7),inset:(x:3pt,y:3.9pt),linehead,
th[站集],th[组合数],th[均值],th[最少],th[下四分位],th[中位数],th[上四分位],th[最多],linemid,
..(0,1,2,6).map(countrow).flatten(),lineend)
#note[没有空交集，三个区域在各时刻均有站。65° ≤ |磁纬| ≤ 75° 定义极光带，磁地方时不早于 18 时或不晚于 6 时定义夜侧。]

#let data=csv("plots/readout_effect.csv").slice(1)
#let region=("auroral_65_75","auroral_nightside","nightside_18_06")
#let row(j)={
 let k=calc.rem(j,3)
 let sel=if j < 3{"available"}else{"common"}
 let cell(key)={
   let r=data.find(r=>r.first()==region.at(k) and r.at(1)==sel and r.at(3)==key)
   assert(r.at(2)=="49" and r.at(7)=="percentage_points")
   let val(q)=fix(float(r.at(q)),2,signed:true)
   [#val(4)（#val(5)，#val(6)）]
 }
 (if j < 3{"逐时"}else{"交集"},("极光带","夜侧极光带","整个夜侧").at(k),
 ..("event_minus_quiet","event_minus_risk","risk_minus_quiet").map(cell))
}
#tabtitle("S7e",[相对均匀分配的权重超额。表内为配对差（95% 区间），单位为百分点])
#{
show table: set text(size:9.05pt)
table(columns:(0.47fr,0.96fr,1.58fr,1.58fr,1.58fr),align:(left,left,center,center,center),inset:(x:1.2pt,y:4.0pt),fill:(i,j)=>if j==1 or j==4{rgb("#eaf3f1")}else{none},
linehead,th[站集],th[区域],th[事件减平静],th[事件减风险],th[风险减平静],linemid,..range(3).map(row).flatten(),linemid,..range(3,6).map(row).flatten(),lineend)
}
#note[先平均每次事件的两个时距，再以三组配对为单位有放回抽取 49 项，重复 5,000 次，报告第 2.5 和 97.5 百分位。小数独立舍入。区间未经多重校正。]

#sub[为何换对照后的差异较小]
在逐时站集上，极光带的超额权重在平静时只有 0.59 个百分点，风险时为 2.57，首穿事件前为 3.12。只比较交集后，事件减平静仍为 +2.73，事件减风险为 +0.61，后者的区间仍跨零。已有扰动本身即可伴随该区域的读出增强。整个夜侧在风险对照中权重更高，不能将局部极光带和全部夜侧视作同一个区域。

#sub[计算一致性]
共核对 19,992 个站时的有效掩码。CPU 相对原 GPU 存档的 2,646 个逐种子预测差异最大 0.0067 nT，882 个集成值最大 0.0021 nT。S7a 保留原 GPU 结果。S7e 使用相同 CPU 流程重算三组，读出仅代表模型内部权重。离线核验见复现包 readout。
