#import "design.typ": *
#import "plotstyle.typ": fix
#let base-ids=("persistence","ridge_index_sw","mlp_index_sw","nograph_station_gru","gnn_identity","gnn_static_qd","gnn_dynamic_perm","gnn_dynamic_obs")
#let base-lab=("持续性","岭回归","全局 MLP","全站无图 GRU","单位图","静态 QD 图","置换图","实测动态图")
#let xm(kind,target:"dst",thres:-50.0) = {
  let file(k)=csv("plots/"+kind+"_"+k+".csv").slice(1).filter(r=>r.first()==target)
  let ids=base-ids
  let labs=base-lab
  if kind!="bas" { ids.at(5)="gnn_static_geo"; labs.at(5)="地理图" }
  if kind=="blind" {
    ids=("train_mean","ridge_sw","mlp_sw")+ids.slice(3)
    labs=("训练均值","太阳风岭回归","太阳风 MLP")+labs.slice(3)
  }
  if kind=="latency" {labs.at(0)="延迟持续性"}
  let q=file("mean3")
  let e=file("metrics").filter(a=>a.at(1)=="all" and a.at(3)=="ensemble")
  let ci=file("paired_ci").filter(a=>a.at(1)=="all")
  let wr=file("alerts").filter(a=>float(a.at(1))==thres and a.at(3)=="ensemble")
  let score(i,s:"ensemble",period:"all")=q.find(a=>a.at(1)==period and a.at(2)==ids.at(i) and a.at(3)==s)
  let value(i,s:"ensemble",period:"all")=float(score(i,s:s,period:period).at(5))
  let met(i,h)=e.find(a=>a.at(2)==ids.at(i) and a.at(5)==str(h))
  let warn(i)=wr.find(a=>a.at(2)==if i==8 {"regular_dynamic_obs"}else{ids.at(i)})
  let diff(i,s:"ensemble",h:"mean3",lhs:7)={
    let row=ci.find(r=>r.at(2)==ids.at(lhs) and r.at(3)==ids.at(i) and r.at(4)==s and r.at(5)==h)
    let values=row.slice(7,10).map(float)
    if h=="mean3" {assert(calc.abs(values.at(0) - value(lhs,s:s)+value(i,s:s)) < 1e-5)}
    values
  }
  let trip(i,j,d)=range(1,4).map(h=>{
    let m=met(i,h).at(j)
    if m=="NA" or m=="" {"—"}else{fix(float(m),d)}
  })
  let metricrow(i,d)=(labs.at(i),..trip(i,6,d),..trip(i,7,d),..trip(i,8,3))
  let mainrow(i,d)=(..trip(i,6,d),fix(value(i),d))
  let check(i)={
    let w=warn(i)
    assert(int(w.at(7))==int(w.at(8))+int(w.at(9)))
    assert(int(w.at(8))==w.slice(22,25).map(int).sum())
    assert(int(w.at(11))==int(w.at(8))+int(w.at(16)))
    w
  }
  let shortalert(i)={
    let w=check(i)
    let ft=if w.at(10)=="NA" or w.at(10)==""{"—"}else{fix(100*float(w.at(10)),1)}
    (w.at(8),w.at(9),ft,str(int(w.at(23))+int(w.at(24))))
  }
  let total=if kind=="bas" {26242} else {17482}
  assert(range(8).all(k=>int(score(k).at(4))==total))
  (labels:labs,ids:ids,value:value,score:score,met:met,diff:diff,trip:trip,metricrow:metricrow,mainrow:mainrow,warn:check,shortalert:shortalert)
}
#let dst=xm("bas")
#let ae=xm("bas",target:"ae",thres:500.0)
#let hl(i,t)=if i==7{text(fill:teal,weight:"bold",t)}else{t}
#let paired(data1,data2,t1,t2,lab,d1:3,d2:2,warn:false)={
 let row(i)={
   let left=if warn{(data1.shortalert)(i)}else{(data1.mainrow)(i,d1)}
   let right=if warn{(data2.shortalert)(i)}else{(data2.mainrow)(i,d2)}
   (lab.at(i),..left,..right).map(t=>hl(i,t))
 }
 let labelrow=if warn{(th[命中],th[虚警],th[FAR],th[早报])}else{(th[1 h],th[2 h],th[3 h],th[均值])}
 table(columns:(1.8fr,..(1fr,)*8),align:(left,..(right,)*8),inset:(x:2.2pt,y:4.1pt),
   fill:(i,j)=>if j==9{rgb("#eaf3f1")}else{none},
   linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),
   ..(t1,t2).map(v=>table.cell(colspan:4,align:center,th(v))),linemid,
   ..labelrow*2,linemid,..range(8).map(row).flatten(),lineend)
}
#let allmet(data,d:3) = {
 show table: set text(size:8.7pt)
 table(columns:(1.92fr,..(1fr,)*9),align:(left,..(right,)*9),inset:(x:1.5pt,y:3.45pt),
  linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),..([RMSE（nT）],[MAE（nT）],[相关系数]).map(n=>table.cell(colspan:3,align:center,th(n))),linemid,
  ..(th[1 h],th[2 h],th[3 h])*3,linemid,
  ..range(8).map(i=>(data.metricrow)(i,d).map(t=>hl(i,t))).flatten(),lineend)
}
