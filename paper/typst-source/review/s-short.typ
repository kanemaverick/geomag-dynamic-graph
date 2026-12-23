#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S9",[SuperMAG 短事件的 SYM-H 预测])
#sub[窗口、缺测与划分]
在 37 场事件的共同时间轴上，共有 24 段 60 分钟、12 段 61 分钟和 1 段 42 分钟。与图 17 不同，此处不按整场的未来完整度选站。每个窗口读取发布分钟及此前 15 个时刻，站码升序保留最多 84 站。该站须在当前分钟出现、磁坐标有效且过去 15 步至少有一个三分量共同有效差分。此规则在留出集得到每窗 59 至 65 个有效站。训练、验证、测试的有效时长分别为 1,068、481 和 665 分钟，三个时段之间没有相同事件。

全局输入为 SYM-H、归档 $B_z$、太阳风速度、动压和质子密度的水平、差分和有效标志。原档列未在本实验独立确认 $B_z$ 坐标系。对水平量只在窗内向前填充，开头用训练中位数。差分缺测归零并保留标记。335 个测试窗中，204 个窗的速度、动压、密度历史含缺口。三个时效的 SYM-H 均无缺测。冲击前的 165 个起点中有 55、110、165 个目标在冲击时刻或之后。

#sub[与小时图模型的区别]
两层一维卷积宽 16、卷积核长 3，拼接末步与时间平均后，加入坐标与有效比例，映射为 24 维站特征。经两层消息传递、注意力池化及最大池化，拼入全局卷积表征，预测相对当前 SYM-H 的增量。图加自环后按行归一。近邻图使用当前磁坐标下最近 6 站的对称并集，权重 $exp(-theta/0.07802)$，球心角 $theta$ 以弧度计，尺度由训练期近邻角中位数确定。动态图用 $Delta N$ 相关，正边不含自环时在 48 至 1,033 条之间。

种子 42、1024 和 2026。AdamW 学习率 0.001，权重衰减 0.01，随机失活率 0.15，批量 32，梯度范数上限 1，三时效联合均方损失。最多 150 轮，连续 25 轮验证损失未改善超过 $10^(-6)$ 则停训并恢复最佳轮。岭回归在验证期选得 $alpha=1000$。

#let vals=csv("plots/short_summary.csv").slice(1).filter(r=>r.at(1)=="test" and r.at(2)=="all")
#let tags=("persistence","global_ridge","global_mlp","gnn_identity","gnn_magknn","gnn_shuffled","gnn_dynamic")
#let names=("持续性","全局岭回归","全局卷积与 MLP","单位图","磁坐标近邻","置换图","实测动态图")
#let row(i)={
 let d=vals.filter(r=>r.first()==tags.at(i))
 let k=(9,11).map(j=>(5,10,15).map(h=>fix(float(d.find(a=>int(a.at(3))==h).at(j)),3))).flatten()
 (names.at(i),..k)
}
#tabtitle("S9a",[11 场留出压力事件的 335 个窗口。RMSE 见正文表 9])
#table(columns:(1.71fr,..(1fr,)*6),align:(left,..(right,)*6),inset:(x:3pt,y:4.1pt),
linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),table.cell(colspan:3,align:center,th[MAE（nT）]),table.cell(colspan:3,align:center,th[Pearson 相关系数]),table.hline(start:1,end:4,stroke:0.45pt+hair),table.hline(start:4,end:7,stroke:0.45pt+hair),
..(th[5 min],th[10 min],th[15 min])*2,linemid,
..range(7).map(row).flatten(),lineend)
#note[先在每次独立拟合内合并所有窗口计算指标，再平均三次指标。相关包含不同事件基线水平的差异。各事件内相邻窗口高度重叠，未对窗口独立抽样。]

#sub[未来扰动与替图测试]
在全部 1,104 个起点替换未来台站集合和 OMNI 量，现有输入与基础邻接的最大变化为零。另在 5 场事件的固定初始化网络上检验未来扰动，输出不变。训练后仅在验证时把实测图替换为单位图，三种子最大预测改变量为 1.89、1.20 和 8.72 nT。该检验证明模型读取了图，误差是否改善要看表 9 与图 18。
