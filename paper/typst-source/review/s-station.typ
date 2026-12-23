#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S7",[注意力、单站遮挡和对图结构的敏感性])
#sub[用该时刻真实可用的台站作参照]
令 $alpha_(i,t)$ 为台站 $i$ 在读出层经 softmax 归一化的权重，$V_t$ 是有效站集。对区域 $G$ 考察 $U_(G)(t)=sum_(i in G ∩ V_t) alpha_(i,t)-|G ∩ V_t|/|V_t|$。分别取事件及其静日对照前 1、2 小时的均值，以事件为配对单位，重采样 5,000 次。两组可用站均数分别为 48.30 和 47.04。各时刻按自身可用站归一，未强制令事件与静日使用相同台站。

#let region=csv("plots/region_enrichment_summary.csv").slice(1)
#let reg(i)={
  let a=region.at(i)
  let nm=("极光带","夜侧极光带","全部日侧","绝对磁纬 <50°","全部夜侧").at(i)
  let h(k)=fix(100*float(a.at(k)),2,signed:k>=22)
  (nm,h(8),h(9),h(14),h(15),h(22),[#h(23)，#h(24)])
}
#tabtitle("S7a",[区域权重与均匀分配。前四列为 %，超额变化与区间为百分点])
#table(columns:(1.5fr,1fr,1fr,1fr,1fr,1.1fr,1.72fr),align:(left,right,right,right,right,right,center),inset:(x:2.6pt,y:5pt),
linehead,th[区域],th[事件权重],th[事件均匀],th[静日权重],th[静日均匀],th[超额变化],th[95% 区间],linemid,
..(0,1,4,2,3).map(reg).flatten(),lineend)
#note[区域存在交叠。日侧与夜侧互补，故对应的超额变化符号相反。区域比较未校正多重性。磁纬和地方时已作为输入，固定纬度带并不表示随磁暴移动的极光卵边界。]

#sub[两种干预衡量不同的模型依赖]
第一种干预在 98 个发布时刻逐站清除该节点的 12 小时输入和图信号，重新计算所有相关、度归一化和全站读出。先集成三个种子，再对三个时效的绝对预测改变量取平均。最低权重站为 0.040 nT，最高权重站为 0.861 nT。逐时在有效站之间计算权重与改变量的 Spearman 相关，再按事件平均，均值为 0.549。遮挡同时改变观测和归一化，不能将全部变化归于注意力。

第二种干预保留所有输入和训练好的动态图模型参数，只替换推理时的图。表 S7b 显示模型确实读取邻接结构，然而改变输出与改善平均误差是两项不同的性质。正文表 4 各种图均独立重训，避免把训练与推理使用不同图造成的分布偏移当作拓扑收益。

#let swap=json("plots/swap_graph_sensitivity.json")
#let ss(i) = {
  let rr=("42","123","456").map(s=>swap.at(s).at(("identity","static_geo","dynamic_perm").at(i)))
  let mag=rr.map(a=>fix(a.mean_abs_diff_vs_obs_nT,3))
  let dif=rr.map(a=>fix(a.delta_mean_rmse_vs_obs,4,signed:true))
  (("单位图","地理图","置换图").at(i),..mag,..dif)
}
#tabtitle("S7b",[替图后的绝对输出变动与 $R$ 差，均为 nT，以原动态图推理为参照])
#table(columns:(1.18fr,..(1fr,)*6),align:(left,..(right,)*6),inset:(x:2.4pt,y:4.8pt),
linehead,[],table.cell(colspan:3,align:center,th[平均绝对输出变动]),table.cell(colspan:3,align:center,th[替图减原图的 $R$]),linemid,
th[替换为],..(th[种子 42],th[123],th[456])*2,linemid,
..range(3).map(ss).flatten(),lineend)
#note[各列直接报告单个训练结果。替换图后没有重新训练或改变目标。单位图下三个种子的 $R$ 变化并不同号。]

#let sta=csv("plots/station_attention_summary.csv").slice(1).filter(r=>r.at(13)!="")
#let top=sta.sorted(key:r=> -float(r.at(13))).slice(0,5)
#let staRow(r)=(r.first(),fix(float(r.at(3)),1,signed:true),r.at(6),r.at(7),
  ..(8,10,13).map(j=>fix(100*float(r.at(j)),3,signed:j==13)))
#tabtitle("S7c",[受扰时段相对静日的超额读出权重增幅最高的五站，按该站有值时刻平均])
#table(columns:(0.79fr,0.84fr,0.97fr,0.97fr,1.35fr,1.35fr,1.47fr),align:(left,..(right,)*6),inset:(x:2.8pt,y:3.85pt),
linehead,th[站码],th[磁纬 °],th[事件次数],th[静日次数],th[事件权重 %],th[静日权重 %],th[增幅 / 百分点],linemid,
..top.map(staRow).flatten(),lineend)
#note[“次数”指有效的发布时刻数，每组上限 98。最后一列先扣除各自时刻的均匀权重，再比较两组，故不等于前两列的差。排序来自测试事件，用来定位图 10 中的台站，不用于站点筛选或显著性推断。]
