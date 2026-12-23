#import "design.typ": *
#import "plotstyle.typ": fix
#import "metrics.typ": names,tags,tablefit
#titleline("S6.2",[既有的 Dst 预测能否把早报机会排在前面？])
#sub[不选报警线，比较排序]
对表 4 的九种全球站网预报作事后检验。沿用最近 24 小时均高于 −50 nT 的 15,070 个时刻，不另训练分类器。取第 2 和第 3 小时预测 Dst 的较小值并变号，记作 $S_(23)$。分数越高，预测的扰动越强。只有首次越线发生在第 2 或第 3 小时，才有严格早于目标小时开始的机会。这类时刻有 99 个，占 0.657%。若第 1 小时就越线，该时刻仍保留为阴性。对照分数 $S_(123)$ 使用三个时效，其阳性包括第 1 小时，共 149 个，占 0.989%。

#let a=csv("plots/op_metrics.csv").slice(1)
#let d=csv("plots/op_contrasts.csv").slice(1)
#let row(i)={
  let score(s)={
    let f(x)=fix(100*float(x),2)
    let r=a.find(u=>u.first()==s and u.at(1)==tags.at(i))
    let fields=(f(r.at(6)),fix(float(r.at(7)),3))
    if i==8 { return (..fields,"—","—") }
    let c=d.find(u=>u.first()==s and u.at(2)==tags.at(i))
    assert(c.at(14)=="5000" and c.at(15)=="0")
    let delta(j)=fix(100*float(c.at(j)),2,signed:true)
    (..fields,delta(7),delta(8)+" 至 "+delta(9))
  }
  (names.at(i),..score("S23"),..score("S123")).map(z=>tablefit(i,z))
}
#tabtitle("S6e",[同一批预报对两种首次越线机会的排序能力])
#{
  show table: set text(size:8.45pt)
  let h=(th[AP],th[AUC],th[差],th[95% 区间])
  table(columns:(1.55fr,..(0.65fr,0.64fr,0.70fr,1.73fr)*2),align:(left,..(right,right,right,center)*2),inset:(x:1.55pt,y:3.85pt),
    linehead,table.cell(rowspan:2,align:left+horizon,th[方法]),
    table.cell(colspan:4,align:center,th[第 2 或第 3 小时，严格早报]),table.cell(colspan:4,align:center,th[第 1 至第 3 小时，含起点发报]),linemid,
    ..h*2,linemid,..range(9).map(row).flatten(),lineend)
}
#note[AP 为平均查准率（%），AUC 为 ROC 曲线下面积。差值为实测动态图减本行的 AP，单位为百分点。按分数降序处理，并列分数一次纳入，以各次查全率增量加权查准率。在原始时间轴上配对抽取 105 个七日块，共 5,000 次。每次重算两条曲线的 AP，取差值的百分位区间，未作多重校正。]

#im("opfig.pdf","两个机会定义下持续性、单位图与实测动态图的查准率与查全率",w:96%)
#cap("S6",[两种定义下的查准率与查全率。],[同一次首穿在 a 中至多产生两个阳性时刻，在 b 中至多三个。改变了阳性集合和评分时效，两幅图的面积之差不能当作同一任务的模型退化。分数仅用于排序。])

#let thresh=csv("plots/op_threshold.csv").slice(1)
#assert(thresh.len()==18)
#assert(thresh.find(r=>r.first()=="S23" and r.at(1)=="gnn_dynamic_obs").slice(4).map(int)==(45,6,28,9,2))
#sub[高分也可能已经太晚]
实测动态图的严格早报 AP 比单位图低 0.18 个百分点，区间跨零。与地理图和置换图相比则分别低 0.86 和 0.74 个百分点。若连第 1 小时也计入机会，这两项区间均跨零。这些结果没有显示动态图能更准确地挑出仍来得及早报的时刻。

以 $S_(23) ≥ 50$ nT 为例，不合并也不冷却时，动态图有 45 个时刻达线。其中 28 个在第 1 小时就首穿，仅 9 个在第 2 小时、2 个在第 3 小时首穿，其余 6 个未首穿。此处 11 个严格早报时刻可重复指向同一事件，和主文的逐场早报数不同。
