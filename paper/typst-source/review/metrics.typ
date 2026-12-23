#import "design.typ": *
#import "plotstyle.typ": fix
#let names=("持续性","环电流方程","岭回归","全局 MLP","全站无图 GRU","单位图","地理图","置换图","实测动态图")
#let tags=("persistence","obrien_mcpherron_2000","ridge_dst_sw","mlp_dst_sw","nograph_station_gru","gnn_identity","gnn_static_geo","gnn_dynamic_perm","gnn_dynamic_obs")
#let tablefit(i,v)=if i==8 {text(weight:"bold",fill:teal,v)} else {text(v)}
#let shades(i,j)=if j==9 {rgb("#eaf3f1")} else {none}
#let nums=csv("plots/ensemble.csv").slice(1)
#let warn=csv("plots/warning_audit_frozen_24h_summary.csv").slice(1)
#let coolset=csv("plots/warning_at_risk_3h_cooldown_summary.csv").slice(1)
#let wr(i,q,mode:"pre_upto_3h")=warn.find(r=>r.at(0)==tags.at(i) and float(r.at(3))==q and r.at(4)==mode)
#let wc(i,q)=coolset.find(r=>r.at(0)==tags.at(i) and float(r.at(3))==q and r.at(1).starts-with("ensemble"))
#let pc(x,y)=if int(y)==0 {"—"} else {fix(100*int(x)/int(y),1)}
#let warnrow(i,q)={
  let row=wr(i,q)
  let c=wc(i,q)
  let hits=int(row.at(6))
  let f=int(row.at(9))
  let denom=int(row.at(8))
  let lead=row.slice(15,18).join(" / ")
  let csi=hits/(int(row.at(5))+f)
  (names.at(i),str(hits),row.at(7),str(denom),str(f),pc(hits,row.at(5)),pc(f,denom),fix(csi,3),lead).map(s=>tablefit(i,s))
}
#let warnfull(q)=table(columns:(1.52fr,0.65fr,0.65fr,0.66fr,0.69fr,0.8fr,0.79fr,0.8fr,1.27fr),
inset:(x:3pt,y:4.4pt),align:(left,right,right,right,right,right,right,right,center),fill:shades,
linehead,th[模型],th[命中],th[漏报],th[报警],th[虚警],th[POD],th[FAR],th[CSI],th[1 / 2 / 3 h],linemid,..range(9).map(i=>warnrow(i,q)).flatten(),lineend)

