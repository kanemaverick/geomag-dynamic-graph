#import "design.typ": *
#import "xmetrics.typ": *
#import "plotstyle.typ": fix
#titleline("S9.2",[极区站网的完整预报指标与训练敏感性])
#tabtitle("S9c",[2006—2008 年 Dst 集成预测的逐时效指标])
#allmet(dst)
#tabtitle("S9d",[同一批测试起点的 AE 集成预测指标])
#allmet(ae,d:2)
#note[两个目标分别建模。单位图、静态 QD 图、置换图和实测动态图各有 91,387 个可训练参数，相同种子的初始参数一致。用 $N,E,Z$ 及水平模计算 48 小时中位异常和一阶差分。相关图只用 $Delta N$，门槛 $r ≥ 0.7$。输入中各自的历史指数与训练增量以 Dst 1 nT、AE 10 nT 为单位，表格还原为 nT。]
#sub[不同随机初始化下的结果]
Dst 的实测动态图减单位图 $Delta R$ 在种子 42、123、456 下依次为 −0.0209、+0.0143、−0.0111 nT。AE 的对应值为 −0.567、−1.717、−1.506 nT。三个种子在 AE 上的三时效平均差均为负，但单次训练的各时效并非都如此。种子 456 的 1 小时差为 +0.026 nT（95% 区间 −0.449 至 +0.506）。集成后 AE 三个时效的差为 −0.593、−1.471、−1.726 nT。三个初始化无法充分刻画训练随机性。

#sub[重复计算与时间隔离]
两组各有 18 次训练，分别记录 531、378 轮。每个目标在四个测试窗、18 个网络上各执行 72 次未来扰动检查，改变后续的台站、磁地方时、太阳风及目标均未改变当前预报。另作 72 次人为全站缺测检查，输出均为有限值。在 12 个窗口独立复算 27,336 个站对。档案的年度基线可能使用未来观测，以上审计只能验证档案进入模型之后的运算。

#let annual=csv("plots/bas_paired_ci.csv").slice(1).filter(r=>r.at(2)=="gnn_dynamic_obs" and r.at(3)=="gnn_identity" and r.at(4)=="ensemble" and r.at(5)=="mean3" and r.at(1)!="all")
#let yrline(t,yr)={
 let r=annual.find(r=>r.first()==t and r.at(1)==yr)
 let z=if t=="ae"{ae}else{dst}
 let p(i)=fix((z.value)(i,period:yr),3)
 let v(j)=fix(float(r.at(j)),3,signed:true)
 ((if t=="ae"{"AE"}else{"Dst"})+"　"+yr,r.at(6),p(4),p(5),p(6),p(7),v(7),v(8)+" 至 "+v(9))
}
#let group(t)=("2006","2007","2008").map(y=>yrline(t,y)).flatten()
#tabtitle("S9e",[分年度的三时效平均 RMSE。差值和区间均针对动态图减单位图，单位为 nT])
#table(columns:(1.12fr,0.68fr,0.87fr,0.87fr,0.87fr,0.87fr,0.87fr,1.67fr),align:(left,..(right,)*7),inset:(x:2.5pt,y:3.6pt),
linehead,th[目标与年份],th[起点数],th[单位],th[静态],th[置换],th[动态],th[差值],th[95% 区间],linemid,
..group("dst"),linemid,..group("ae"),lineend)
#note[按最后一个输入小时的 UTC 起始年份分组。采用全测试段的配对日历块，每次抽样时将该年以外的行权重设为零。三个年度共用模型，未按年重新训练或另选阈值。]

#note[在本机复算极区分块区间时，原程序出现 6 条矩阵乘法运行警告。另用不依赖该矩阵乘法的算法逐项复核，896 个区间与汇总结果一致。测试起始 23 个资格标记只能按可见前缀核查，详见 audit/polar_check.log。]
