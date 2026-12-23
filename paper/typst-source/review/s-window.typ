#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S2.4",[密度的逐时变化来自滑窗的哪一端？])
#sub[固定参与比较的站对]
一次 12 小时滑窗更新同时移出 $u=t-12$ 并纳入 $v=t$ 两个时刻的差分。记其间的 11 个时刻为 $C$。取新旧窗各自合格站对的交集。仅为分解增量，再要求这些站对在 $C$ 和 13 点并集上也能计算相关。核心至少有 9 个共同有效差分。本次没有因方差退化而进一步排除的站对。

在相同站对上计算核心、旧窗、新窗和并集的正边密度，分别为 $d_0,d_u,d_v,d_(u v)$。先进入后移出与先移出后进入可能得到不同的单项贡献。对两个次序等权平均，得
$ I=frac((d_v-d_0)+(d_(u v)-d_u),2), quad O=frac((d_0-d_u)+(d_v-d_(u v)),2). $
令 $R=J-(d_v-d_u)$ 表示有效站对改变的余量，则恒有 $J=I+O+R$。这里用 $R$ 标记余量，和预报章节的误差指标无关。所有项均保留正负号。

#im("windowfig.pdf","5 月 10 日四个窗口的边数与 128 个警报时刻的滑窗两端贡献",w:98%)
#cap("S4a",[新观测与旧观测对密度更新的贡献。],[a 在 903 个站对上，进入贡献为 $306/903$，移出贡献为 $-2/903$。b 斜线表示两项相等。绿色圆圈标出左图时刻，已计入命中组。横轴和纵轴范围不同。])

#let summ=csv("plots/window_summary.csv").slice(1)
#let counts=csv("plots/window_counts.csv").slice(1)
#let showrow(i)={
 let k=counts.at(i)
 let v=summ.filter(r=>r.first()==k.first())
 let s(y)=fix(100*float(y.at(3)),3,signed:true)
 (("合格时刻","实际发报","命中","虚警").at(i),if i==0{"15,070"}else{k.at(1)},..v.map(s),k.at(10)+" / "+k.at(2))
}
#tabtitle("S2g",[每组的均值分解（百分点）。最后一列仅在达到原触发阈值的时刻计数])
#table(columns:(1.15fr,0.82fr,..(0.97fr,)*4,1.4fr),inset:(x:3pt,y:4.5pt),align:(left,..(right,)*6),
linehead,th[组别],th[时刻数],th[$J$],th[进入 $I$],th[移出 $O$],th[余量 $R$],th[$I>J/2$ 的次数],linemid,
..range(4).map(showrow).flatten(),lineend)
#note[143 次达到阈值，15 次被冷却规则抑制。128 次警报中有 9 次站对集合发生变化，未出现 $|R|>J/2$。逐次贡献由整数边数和分母复算，见 window/alerts.csv。]

128 次发报中 112 次的进入项超过总增量的一半，15 次移出项过半，1 次两项相同。进入项过半的 112 次中，101 次为虚警。该分解以已发警报为条件，不改变既有判据。两个算术项不能分别对应两种磁层物理过程。
