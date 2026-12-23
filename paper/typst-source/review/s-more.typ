#import "design.typ": *
#import "metrics.typ": tags,names
#import "plotstyle.typ": fix
#titleline("S9.3",[2025 年低覆盖外推和模型重建])
#sub[空间采样与样本边界]
重新请求冻结名单中所有站的 2025 年资料。只有 CBI、CKI、CLF、CNB、EYR、GNG、HUA、KDU、KNY、LRV、MCQ、MMB、SBL、TDC 和 TSU 各有 12 个月的定值记录。未因全年覆盖调整名单。按原时间网格分块处理，每块读取左侧 59 个小时。使用冻结的训练统计量，置换时以 2012 年初为统一序号零点。2025 年共 8,760 个整小时，京都暂定 Dst 逐时与 OMNI2 相同，最低 −217 nT。无当前指数或标签缺失。

同小时屏蔽实验在输入前将不在 2025 年名单内的 53 站全部设为缺测，保留其余站本身的断档。三情景的有效站数范围为 36 至 55、13 至 15、13 至 15，分别有 0、6、3 个时刻没有正边达标。仍保留有效站自环。带符号图与绝对值图逐个核对归一化后的绝对权重，未因孤立时刻删除任何样本。

#let arr=csv("plots/ext_metrics.csv").slice(1).filter(r=>r.at(0)=="year_2025" and r.at(2)=="ensemble")
#let tags2=tags+("gnn_absolute","gnn_signed")
#let labs=names+("绝对值图","带符号图")
#let row(i)={
 let d=arr.filter(r=>r.at(1)==tags2.at(i))
 let k=(5,6,7).map(j=>(1,2,3).map(h=>fix(float(d.find(a=>a.at(3)=="h"+str(h)).at(j)),3))).flatten()
 (labs.at(i),..k)
}
#tabtitle("S9f",[2025 年 8,698 个起点上的三种子集成结果。持续性及解析、线性基线为确定性方法])
#block[
#show table: set text(size:8.7pt)
#table(columns:(1.73fr,..(1fr,)*9),align:(left,..(right,)*9),inset:(x:2pt,y:4.3pt),
linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),..([RMSE（nT）],[MAE（nT）],[相关系数]).map(n=>table.cell(colspan:3,align:center,th(n))),linemid,
..(th[1 h],th[2 h],th[3 h])*3,linemid,
..range(11).map(row).flatten(),lineend)
]
#note[训练和验证分别固定在 2012—2021 年和 2022 年。先在相同发报时刻对三个预测求平均，再计算各时效指标。年内前 59 小时作为历史缓冲，末 3 小时作预测目标缓冲。]

#sub[同一预测的重建与重采样]
恢复实测动态图的三份权重。MLP、无图 GRU、单位图、地理图和置换图按原平台和种子重训，另加绝对值图和带符号图，共 21 次拟合、383 条逐轮记录。把重建预测与主实验的 1,416,042 个值逐项对齐。除岭回归重复行有一处相差 $1.49 times 10^(-8)$ nT，神经网络的单精度结果逐值一致。

追加实验用真实连续的 48 小时移动块。按原小时起点所属年份分层，不允许跨缺口或跨年。在长度为 $n$ 的每段中，抽 $floor(n/48)$ 个完整块，若有余数则另抽一个对应长度的连续子块。各模型共享起点，2,000 次重采样。这里的 48 小时区间与表 S4d 的环形区间略有不同。

#let overlap=csv("plots/mask_overlap.csv").slice(1).filter(r=>r.at(2)=="pre_upto_3h")
#let overlaprow(i) = {
 let r=overlap.filter(a=>a.at(0)==tags2.at(i))
 (labs.at(i),..("-50","-100").map(t=>r.find(a=>a.at(1)==t).slice(6,10)).flatten())
}
#tabtitle("S9g",[测试期同一事件在全网和 15 站屏蔽条件下的命中交集，按 24 小时间隔合并发报])
#block[
#show table: set text(size:8.9pt)
#table(columns:(1.96fr,..(1fr,)*8),align:(left,..(right,)*8),inset:(x:1.5pt,y:3.0pt),
linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),..([−50 nT，共 50 场],[−100 nT，共 17 场]).map(n=>table.cell(colspan:4,align:center,th(n))),linemid,
..(th[共同],th[仅全网],th[仅屏蔽],th[均漏报])*2,linemid,
..range(4,11).map(overlaprow).flatten(),lineend)
]
#note[全网保留原有缺测。仅全网、仅屏蔽分别指在一个条件下独有的命中。实测动态图丢失 11 场和 5 场，没有新增命中。它们是同一批测试事件上的配对计数。]
