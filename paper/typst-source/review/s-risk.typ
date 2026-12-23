#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S6.1",[把网络统计量加入越线概率模型])
#sub[分层输入与评分]
另一项探索直接拟合未来 3 小时内首次越过 −50 nT 的概率。A 含 Dst 的水平、1、3、6 小时变化及 12 小时最低值，另含 $B_s,V,n_p,P,E_y$ 的当前值与 3、12 小时均值和最大值。B 再加有效站数、各站波动的中位数、绝对差分的平均值和共模解释比。C 在 B 上加密度、跨纬带密度、传递性、最大分量占比、去纬度共模后的密度，以及各自的 3 小时变化。每项另有缺失标志，共 60、68、88 列。

连续特征按训练中位数补缺，再按训练均值和标准差标准化。用 L2 正则逻辑回归（$C=1$，不加类权重）和深度 3 的梯度提升树（120 棵，学习率 0.05，叶节点至少 20 例）。每段首 36、末 3 小时隔离，故比 S6 每段多 23 小时。训练、验证、测试分别有 80,453、7,999、15,093 个合资格时刻。测试阳性率仅 149/15,093，即 0.987%。

#let r=csv("plots/risk_scores.csv").slice(1)
#let a=csv("plots/risk_alerts.csv").slice(1)
#let row(v)={
  let m=v.at(1)
  let w=a.find(z=>z.first()=="test" and z.at(1)==m)
  let vld=r.find(z=>z.first()=="val" and z.at(1)==m)
  let nm=if v.at(2)=="logreg" {"逻辑回归"}else{"提升树"}
  let q=[#nm #v.at(3)]
  (q,fix(float(vld.at(8)),3),fix(float(v.at(8)),3),fix(float(v.at(9)),5),fix(float(v.at(11)),3),fix(float(w.at(2)),3),w.at(10),w.at(12),str(int(w.at(20))+int(w.at(21))))
}
#tabtitle("S6d",[概率模型的排序、概率误差和事件报警])
#table(columns:(1.51fr,0.98fr,0.98fr,0.99fr,0.85fr,0.8fr,0.7fr,0.7fr,0.7fr),align:(left,..(right,)*8),inset:(x:2.1pt,y:4.1pt),
linehead,th[模型],th[验证 AP],th[测试 AP],th[Brier],th[AUC],th[阈值],th[命中],th[虚警],th[早报],linemid,
..r.filter(v=>v.first()=="test").map(row).flatten(),lineend)
#note[AP 为按查全率增量加权的平均查准率，越大越好。Brier 为概率对 0/1 结局的均方误差，越小越好。AUC 指 ROC 曲线下面积。各模型用验证年概率的第 99 百分位作报警线，冷却规则及早报定义同 S5。除验证 AP 和阈值外均列测试值。]

#im("riskfig.pdf","增加网络量前后的逻辑回归查准率与查全率阶梯曲线和校准图",w:96%)
#cap("S5",[相同 15,093 个时刻的概率检验。],[a 两条曲线旁的数字为 AP。b 每点为一个非空概率分箱。B 与 C 落在 0.5 以上箱的分别为 114 与 103 个窗口，平均预报约 78%，观测为 66.7% 与 65.0%。同一事件连续窗口相关。])

相对 B，C 的 AP 在逻辑回归中低 0.0237，7 日日历块重采样 2,000 次的 95% 区间为 −0.0385 至 −0.0114，在提升树中差为 −0.0073（−0.0199 至 +0.0068）。14 天块的区间分别为 −0.0401 至 −0.0109 及 −0.0195 至 +0.0044。该探索开始时已有物理检验结果，仍需独立样本确认。
