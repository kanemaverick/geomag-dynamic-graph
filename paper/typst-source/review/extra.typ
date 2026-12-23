#import "design.typ": *
#import "plotstyle.typ": fix
#import "metrics.typ": names,tags
#titleline(11,[台站覆盖、边的符号与指数可用性])
#sub[11.1　把台站缺测与年份变化分开]
取得主结果后，我们分别改变台站覆盖、连边符号和历史指数的可用时间。归档时 2025 年只有原 68 站中的 15 站提供定值观测。若直接将当年误差与前两年比较，太阳风驱动强度、事件数与台站覆盖会同时改变。为此，我们保留 2023—2024 年的 17,482 个起点、权重与太阳风输入，从全部站点历史中屏蔽这 15 站以外的记录，重建邻接与有效站掩码。平均有效站数从 47.37 降到 14.82。再将同一批模型用于 2025 年的 8,698 个合格起点，平均 14.77 站。

#let ext=csv("plots/ext_overview.csv").slice(1)
#let sen=csv("plots/ext_warning_summary.csv").slice(1).filter(r=>r.at(2)=="ensemble" and r.at(3)=="-50" and r.at(4)=="pre_upto_3h")
#let ids=tags+("gnn_absolute","gnn_signed")
#let labs=names+("绝对值图","带符号图")
#let row(i)={
 let m=ids.at(i)
 let a=ext.find(r=>r.first()==m)
 let cs=("full_2324","masked_2324","year_2025").map(s=>{
    let r=sen.find(v=>v.first()==s and v.at(1)==m)
    r.at(10)+" / "+r.at(8)
 })
 (labs.at(i),..a.slice(1,4).map(v=>fix(float(v),3)),..cs).map(v=>if i==8{text(weight:"bold",fill:teal,v)}else{text(v)})
}
#tabtitle(10,[三种观测条件下的平均误差与 −50 nT 首次越线预警])
#table(columns:(1.48fr,1fr,1fr,1fr,1fr,1fr,1fr),inset:(x:3pt,y:3.5pt),align:(left,..(right,)*6),
linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),table.cell(colspan:3,align:center,th[三时效平均 RMSE（nT）]),table.cell(colspan:3,align:center,th[命中次数 / 虚警次数]),table.hline(start:1,end:4,stroke:0.45pt+hair),table.hline(start:4,end:7,stroke:0.45pt+hair),
..(th[原网],th[留 15 站],th[2025])*2,linemid,
..range(11).map(row).flatten(),lineend)
#note[原网与留 15 站均为 2023—2024 年，50 个可报事件。2025 年 33 个事件中 32 个可报。使用 24 小时合并规则。右侧每格列出两种次数，斜线不表示比率。]

#im("extfig.pdf","移除台站后的误差增量和边符号的贡献",w:98%)
#cap(19,[减少观测与改变边权的效应。],[均为配对差和 95% 区间。a 对同一时刻屏蔽台站，七种使用台站的模型误差均增加。b 在各情景内对比两种图，横轴尺度与 a 不同。采用分年、不跨边界的 48 小时移动块，抽样 2,000 次。])

对于实测动态图，屏蔽使 $R$ 增加 0.095 nT（0.033 至 0.155），相对升高 1.44%。50 场中两网共同命中 22 场，仅原网命中 11 场，仅稀疏网命中 0 场，虚警各 13 次。屏蔽后减少的命中占原命中数的三分之一。−100 nT 阈值下，两网共同命中 5 场，仅原网命中 5 场。
