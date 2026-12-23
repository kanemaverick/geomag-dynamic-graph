#import "design.typ": *
#import "plotstyle.typ": *
#import "snapshots.typ": panel
#show: d=>chartbase(d,h:123.6)
#panel([a],"S2",[5 月 10 日 18 时　动压升高],0.4,0)
#panel([b],"S3",[5 月 11 日 03 时　实测谷值],85.8,0)
#for (x,c,t) in ((3,rust,"高纬站"),(24,ink,"中纬站"),(45,teal,"低纬站")){
  dot(x,55.5,r:0.9,col:c)
  lab(x+2.6,55.5,t,sz:7.65pt,side:left)
}
#stroke(65,55.5,71,55.5,pen:0.8pt+rust)
#lab(73,55.5,[高低纬间],sz:7.65pt,side:left)
#stroke(93,55.5,99,55.5,pen:0.8pt+cool)
#lab(101,55.5,[其他连边],sz:7.65pt,side:left)
#lab(164.7,55.5,[UTC　·　小时末],sz:7.55pt,c:muted,side:right)
#ptitle("c",0.6,63.3,[地磁暴指数 Dst（nT）])
#for (x,c,t) in ((104,ink,"观测"),(125,rust,"提前 3 小时的预报")){
 stroke(x,63.3,x+6,63.3,pen:1.2pt+c)
 lab(x+7.8,63.3,t,sz:8pt,side:left,c:c)
}
#let a=csv("plots/may_forecast.csv").slice(1).filter(r=>r.first()=="gnn_dynamic_obs" and r.at(1)>="2024-05-10T09" and r.at(1)<="2024-05-11T14")
#assert(a.len()==30)
#let x(k)=13+5.17*k
#let y(v)=72+(100 - v)*0.081
#for k in (-400,-300,-200,-100,0,100){
 lab(x(0)-2.1,y(k),sgn(k),sz:7.65pt,c:muted,side:right)
 stroke(x(0),y(k),x(29),y(k),pen:if k==0{0.7pt+hair}else{0.36pt+pale})
}
#for (k,v) in ("10 日 09","12","15","18","21","11 日 00","03","06","09","12").enumerate(){
 lab(x(3*k),120.1,v,sz:7.85pt,c:muted)
 stroke(x(3*k),y(100),x(3*k),y(-437),pen:0.38pt+pale)
}
#for (k,t,c) in ((9,[a],teal),(11,[首次越线],rust),(18,[b],teal)){
 stroke(x(k),y(100),x(k),y(-437),pen:dash(c,width:0.72pt))
 lab(x(k),69.6,t,sz:8.1pt,c:c,b:"bold")
}
#for (j,c) in ((5,rust),(2,ink)){
 let ys=a.map(r=> y(float(r.at(j))))
 curve(range(30).map(x),ys,1.15pt+c)
 for (k,d) in ys.enumerate() {dot(x(k),d,r:0.79,col:c,outline:0.34pt+white)}
}
#dot(x(18),y(-406),r:1.15,col:ink,outline:0.45pt+white)
#dot(x(18),y(-272.227),r:1.15,col:rust,outline:0.45pt+white)
#lab(x(18)-2.1,y(-406)+2.45,[−406],sz:8.25pt,c:ink,b:"bold",side:right)
#lab(x(18)+1.8,y(-272.227)-2.2,[−272],sz:8.25pt,c:rust,b:"bold",side:left)
#dot(x(21),y(-385.75),r:1.08,col:rust,outline:0.45pt+white)
#lab(x(21)+1.7,y(-385.75)+2.2,[−386],sz:8.15pt,c:rust,b:"bold",side:left)
