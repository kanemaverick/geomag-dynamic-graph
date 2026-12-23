#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:60)
#let bs=csv("plots/bootstrap_paired_ci.csv").slice(1)
#let models=("gnn_identity","gnn_static_geo","gnn_dynamic_perm","nograph_station_gru")
#let m=("单位图","地理图","置换图","无图 GRU")
#let y(k)=21+k*7.6
#panelrect(0.4,y(0)-3.55,165.2,7.10,rgb("#eef5f4"))
#lab(1.2,4.1,[RMSE 之差（nT）],sz:8.5pt,c:ink,b:"bold",side:left)
#lab(164.3,4.1,[负值表示实测动态图误差较小],sz:7.85pt,c:muted,side:right)
#stroke(1,8.4,164.6,8.4,pen:0.45pt+hair)
#for (i,title) in m.enumerate(){lab(1.2,y(i),title,sz:8.0pt,c:if i==0 {teal}else{ink},b:if i==0 {"bold"}else{"regular"},side:left)}
#for (j,hh) in ("h1","h2","h3","mean3").enumerate(){
  let x0=24+j*35.6
  let x(q)=x0+29.25*(q+0.08)/0.22
  let head=("1 h","2 h","3 h","三时效平均").at(j)
  lab(x(0.03),12.9,head,sz:8.7pt,c:if j==3 {teal} else {ink},b:"bold")
  for q in (-0.05,0,0.05,0.10){
    stroke(x(q),17,x(q),47.6,pen:if q==0 {0.75pt+muted} else {0.35pt+pale})
    lab(x(q),51.15,if q==0 {"0"} else {fix(q,2)},sz:6.45pt,c:muted)
  }
  for (i,name) in models.enumerate(){
    let a=bs.find(r=>r.at(0)=="gnn_dynamic_obs_vs_"+name and r.at(1)=="seed_ensemble" and r.at(2)==hh)
    let (v,lo,hi)=a.slice(9,12).map(float)
    let c=if i==0 {teal} else {blue}
    stroke(x(lo),y(i),x(hi),y(i),pen:0.94pt+c)
    for q in (lo,hi){stroke(x(q),y(i)-0.92,x(q),y(i)+0.92,pen:0.74pt+c)}
    if j==3 {sq(x(v),y(i),r:1.11,col:c,outline:0.36pt+white)} else {dot(x(v),y(i),r:1.12,col:c,outline:0.36pt+white)}
  }
  stroke(x(-0.08),47.6,x(0.14),47.6,pen:0.42pt+hair)
}
#lab(83.2,57.1,[实测动态图 RMSE 减去各行对照的 RMSE　·　线段为配对 95% 区间],sz:7.8pt,c:muted)
