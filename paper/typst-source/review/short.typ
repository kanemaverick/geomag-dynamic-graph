#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("10.2",[直接用 SuperMAG 台站预报分钟级 SYM-H])
短片段能否支持与主实验相似的图结构检验？使用同一组 37 个 SuperMAG 事件档和其中附带的 OMNI 分钟资料，预测未来 5、10、15 分钟的 SYM-H。按事件年份划分，2011—2013 年 18 场训练，2014 年 8 场验证，2015—2017 年 11 场留出。各段首尾分别留 15 分钟，得到 528、241 和 335 个窗口。第 15 场仍有 12 个合法的冲击后窗口。#citep("22, 23, 38, 39")

每次用过去 15 个分钟的 $Delta N, Delta E, Delta Z$、磁坐标、SYM-H 和太阳风。以 $Delta N$ 至少 12 对有效观测、$r>=0.7$ 连边。共享时间卷积后做两层消息传递，四个图模型各有 11,244 个参数。仅以当前和过去的有效性选站。与小时主实验分开训练和评分。

#tabtitle(9,[留出事件内 SYM-H 的 RMSE（nT）])
#let summary=csv("plots/short_summary.csv").slice(1).filter(r=>r.at(1)=="test" and r.at(2)=="all")
#let names=("持续性","全局岭回归","全局卷积与 MLP","单位图","磁坐标近邻","置换图","实测动态图")
#let tags=("persistence","global_ridge","global_mlp","gnn_identity","gnn_magknn","gnn_shuffled","gnn_dynamic")
#let rows(i)={
 let d=summary.filter(r=>r.first()==tags.at(i))
 (names.at(i),..(7,13).map(k=>(5,10,15).map(h=>fix(float(d.find(r=>int(r.at(3))==h).at(k)),3))).flatten())
}
#table(columns:(1.68fr,1fr,1fr,1fr,1fr,1fr,1fr),inset:(x:3pt,y:3.35pt),align:(left,right,right,right,right,right,right),
linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),table.cell(colspan:3,align:center,th[合并窗口]),table.cell(colspan:3,align:center,th[逐事件等权]),table.hline(start:1,end:4,stroke:0.42pt+hair),table.hline(start:4,end:7,stroke:0.42pt+hair),..("5 min","10 min","15 min","5 min","10 min","15 min").map(t=>th(t)),linemid,
..range(7).map(rows).flatten(),lineend)
#note[左三列在全部 335 窗上计算 RMSE，右三列按 11 个事件等权平均各场 RMSE。对神经网络先分别评分，再在三个种子间求均值。]

#im("shortfig.pdf","11 场留出压力事件中实测动态图与单位图的逐场误差之差",w:96%)
#cap(18,[事件间差异大于平均效应。],[左侧的绿色表示动态图误差较小。方块和横线为按事件等权平均的差值与 10,000 次配对事件自举的 95% 区间。])

三个时效的差值区间均跨零。15 分钟时有 6 场误差下降，但 E29 和 E32 分别升高 2.51 和 1.78 nT。冲击前的 165 个测试窗口，其 15 分钟目标全部到达或越过冲击时刻。缺少连续非事件期，无法据此估计全年虚警率。

#sub[评分随时间尺度与损失函数变化]
5 分钟时，动态图的合并 RMSE 从持续性预报的 10.39 降至 9.17 nT，MAE 却由 6.26 升至 6.35 nT。RMSE 对少数大误差更敏感，两项指标可以给出不同排序。15 分钟时，动态图与单位图的逐场平均差为 +0.21 nT（−0.34 至 +0.87），仅凭这组事件仍难分辨不足 1 nT 的差异。各时效另报 MAE 和相关系数，见补充材料 S9。
