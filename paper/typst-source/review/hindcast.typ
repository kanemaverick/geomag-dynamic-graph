#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:106)
#let obs=csv("plots/may_forecast.csv").slice(1).filter(r=>r.at(1)>="2024-05-10T09" and r.at(1) <= "2024-05-11T14")
#let pred(m)=obs.filter(z=>z.first()==m)
#let main=pred("gnn_dynamic_obs")
#assert(main.len()==30)
#let x(t)=14+5.04*t
#let ts=range(30)
#let xs=ts.map(x)
#let y(q)=12.8+(100 - q)*0.083
#let e(q)=69.0+(250 - q)*0.068
#let legs(idx,yy,name,c,dotted:false)={
  let a=idx
  stroke(a,yy,a+6,yy,pen:if dotted {dash(c,width:1.15pt)}else {1.14pt+c})
  lab(a+7.8,yy,name,sz:7.9pt,c:c,side:left)
}
#ptitle("a",0.6,3,[实测动态图预测 Dst（nT）])
#legs(88,3,[观测],ink)
#legs(108,3,[1 h],teal)
#legs(127,3,[2 h],cool,dotted:true)
#legs(146,3,[3 h],rust)
#ptitle("b",0.6,63.7,[提前 3 小时的预报误差（nT）])
#legs(89,63.7,[持续性],muted,dotted:true)
#legs(123,63.7,[实测动态图],rust)
#for (yy,tks,top,bottom) in ((y,(-400,-300,-200,-100,0,100),100,-450),(e,(-100,0,100,200),250,-120)){
  for t in tks {
    lab(x(0)-1.5,yy(t),sgn(t),sz:7.4pt,c:muted,side:right)
    stroke(x(0),yy(t),x(29),yy(t),pen:if t==0{0.53pt+hair}else{0.34pt+pale})
  }
  for t in range(0,30,step:3){
    stroke(x(t),yy(top),x(t),yy(bottom),pen:0.33pt+pale)
  }
  for t in (11,18){
    stroke(x(t),yy(top),x(t),yy(bottom),pen:dash(if t==11 {rust}else{blue},width:0.61pt))
  }
}
#lab(x(11),9,[首次越线],sz:7.6pt,c:rust,b:"bold")
#lab(x(18),9,[实测谷值],sz:7.6pt,c:blue,b:"bold")
#for (k,c) in ((3,teal),(4,cool),(5,rust),(2,ink)){
  let ys=main.map(v=>y(float(v.at(k))))
  curve(xs,ys,if k==4 {dash(c,width:0.88pt)} else if k==2 {1.23pt+c} else {0.96pt+c})
  for t in ts{
    if k==2 or k==5 {dot(x(t),ys.at(t),r:if k==2 {0.78}else{0.6},col:c,outline:0.2pt+white)}
  }
}
#lab(x(18),58.5,[−406],sz:7.8pt,b:"bold")
#lab(x(18),y(-272.23)-3.2,[−272],sz:7.8pt,c:rust,b:"bold")
#for (k,c) in (("persistence",muted),("gnn_dynamic_obs",rust)){
  let ys=pred(k).map(v=>e(float(v.at(5))-float(v.at(2))))
  curve(xs,ys,if k=="persistence"{dash(c,width:0.89pt)}else {1.08pt+c})
  if k!="persistence"{for t in ts {dot(x(t),ys.at(t),r:0.64,col:c)}}
}
#for (j,t) in range(0,30,step:3).enumerate(){
  lab(x(t),97.7,("09","12","15","18","21","00","03","06","09","12").at(j),sz:7.7pt,c:muted)
}
#lab(x(6),103.1,[5 月 10 日],sz:7.7pt,c:muted)
#lab(x(21),103.1,[5 月 11 日],sz:7.7pt,c:muted)
#lab(164,103.1,[UTC],sz:7.5pt,c:muted,side:right)
