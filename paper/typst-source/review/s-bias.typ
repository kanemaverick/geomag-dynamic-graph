#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S9.7",[首穿时刻的低估与残差分解])
#sub[在目标小时开始之前还能预报多少？]
上一节按起点划分，每个 C 层起点包含三个时效，有两个时效并未指向首穿所在小时。这里仅选出合格起点与首穿恰好对齐的预报值，按时效分别给出结果。以 $h=1$ 为例，发布时恰好进入目标小时。合并 $h=2,3$ 是为了考察在目标小时开始之前至少有一小时提前量的预报。一次首穿至多贡献两个这样的值。

记残差 $e$ 为预测减观测，定义 $"ME"=overline(e)$，方差的分母取样本数。对相同时刻、相同权重，有
$ Delta "MSE" = Delta ("ME"^2) + Delta "Var"(e). $
每个 $Delta$ 都取实测动态图减单位图，平方项先对各模型的偏差平方，再作差。首穿时 Dst 偏正和 AE 偏负均意味着低估地磁活动强度。

#let b=csv("plots/state2_bias.csv").slice(1)
#let lineitem(ex,k)={
 let row=b.find(v=>v.first()==ex and v.at(2)==k)
 let label=("全球 Dst","极区 Dst","极区 AE").at(("wdc_dst","polar_dst","polar_ae").position(r=>r==ex))
 let m(j)=float(row.at(j))
 assert(calc.abs(m(14)+m(17) - m(20)) < 1e-5)
 let h=("1","2","3","2、3").at(("H1","H2","H3","H23").position(v=>v==k))
 let n(j)=fix(m(j),2,signed:true)
 let values=(label,h,row.at(4),n(9),n(10),n(11),n(14),n(17),n(20))
 values.map(x=>if k=="H23"{text(fill:teal,weight:"bold",x)}else{x})
}
#let panel(k)=("H1","H2","H3","H23").map(h=>lineitem(k,h)).flatten()
#tabtitle("S9.7a",[逐首穿目标的平均偏差与均方误差分解。绿色为合并两个早报时效后的重算])
#block[
#show table: set text(size:8.95pt)
#table(columns:(1.12fr,0.75fr,0.48fr,0.95fr,0.95fr,0.79fr,1.12fr,0.95fr,1.12fr),inset:(x:2pt,y:4pt),align:(left,center,..(right,)*7),linehead,
th[目标],th[时效],th[数目],th[单位 ME],th[动态 ME],th[ΔME],th[Δ(ME²)],th[ΔVar],th[ΔMSE],linemid,
..panel("wdc_dst"),linemid,..panel("polar_dst"),linemid,..panel("polar_ae"),lineend)
]
#note[时效单位为小时，ME 及其差值单位 nT，最后三列为 nT²。合并行按所有入选预报值重算，不能同单项行相加。全球有一次 3 小时起点不合格。极区 AE 有 4 场只有 1 小时的机会，另有 1 场只有 1、2 小时的机会。]
#let globalrows=csv("plots/state2_contrasts.csv").slice(1)
#let polarrows=csv("plots/state_contrasts.csv").slice(1)
#let shown(i)={
 let data=if i==0{globalrows}else{polarrows}
 let tar=if i==2{"ae"}else{"dst"}
 let take(t)=data.find(r=>r.at(0)==tar and r.at(1)=="H23" and r.at(8)==t)
 let short(t)={
   let r=take(t)
   fix(float(r.at(12)),3,signed:true)+"（"+fix(float(r.at(13)),3)+", "+fix(float(r.at(14)),3)+"）"
 }
 (("全球 Dst","极区 Dst","极区 AE").at(i),fix(float(take("gnn_identity").at(10)),2),short("gnn_identity"),short(if i==0{"gnn_static_geo"}else{"gnn_static_qd"}),short("gnn_dynamic_perm"))
}
#tabtitle("S9.7b",[仅保留目标起点以前发布的预报。合并 2、3 小时时效的 RMSE 与配对差（nT）])
#block[
#show table: set text(size:8.65pt)
#table(columns:(0.97fr,0.77fr,2fr,2fr,2fr),align:(left,right,right,right,right),inset:(x:1.55pt,y:4.4pt),
linehead,th[目标],th[动态],th[动态减单位],th[动态减静态],th[动态减置换],linemid,
..range(3).map(shown).flatten(),lineend)]
#note[静态图在全球使用地理坐标，在极区使用准偶极磁坐标近似。括号为配对 7 日块 95% 区间，未做多重校正。]

#sub[偏差与预报能力的边界]
在起点前可用的 99 个全球 Dst 预报值上，动态图比单位图的平均偏差低 0.734 nT（差的 95% 区间 −1.020 至 −0.447），合并 RMSE 低 0.533 nT（−0.848 至 −0.321）。两者仍然偏正约 24 nT。在极区 Dst 的 56 个值上，平均偏差的差为 +0.036 nT（−0.447 至 +0.541）。

极区 AE 的 353 个预报值已明显偏低。动态图相对单位图的平均偏差又下降 9.518 nT（−10.783 至 −8.318），残差方差的减少无法抵消平方偏差的增大。合并 RMSE 因而高 8.47 nT（7.19 至 9.83）。模型对大幅增长的低估，以及按越线观测筛选极端时刻，均可能产生这样的条件偏差。它不能代表全期校准误差，也不能直接用于订正下一次预报。
