#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:76.5)
#let pairs=csv("plots/short_events.csv").slice(1).filter(r=>r.first()=="test" and r.at(1)=="all")
#let bs=csv("plots/short_ci.csv").slice(1).filter(r=>r.first()=="dynamic_minus_identity" and r.at(3)=="test" and r.at(4)=="all")
#lab(0.9,3.2,[逐场 RMSE 差（nT）],b:"bold",sz:8.45pt,side:left)
#lab(164.7,3.2,[动态图减单位图　·　按原目录事件编号排列],c:muted,sz:7.65pt,side:right)
#let names=("5 min","10 min","15 min")
#let x0(i)=12.7+i*52
#let x(i,v)=x0(i)+(v+1.2)*11.45
#let y(j)=14.4+j*4.28
#panelrect(0.6,59.9,164.6,6.9,fog)
#lab(1,63.1,[均差],b:"bold",sz:7.35pt,side:left)
#for k in range(11){
  lab(10.6,y(k),"E"+str(27+k),side:right,sz:7.4pt,c:ink)
}
#for i in range(3){
  lab(x(i,0.84),9.05,names.at(i),sz:8.4pt,b:"bold",c:teal)
  for t in (-1,0,1,2) {
    stroke(x(i,t),11.8,x(i,t),67.6,pen:if t==0 {0.64pt+muted}else{0.3pt+pale})
    lab(x(i,t),71.7,sgn(t),sz:7.4pt,c:muted)
  }
  let dd=pairs.filter(r=>int(r.at(2))==5*(i+1))
  assert(dd.len()==11)
  for (k,row) in dd.enumerate() {
    let v=float(row.at(15))
    let c=if v < 0 {teal} else {rust}
    stroke(x(i,0),y(k),x(i,v),y(k),pen:0.77pt+c)
    dot(x(i,v),y(k),r:0.83,col:c)
  }
  let (d,lo,hi)=bs.find(r=>int(r.at(5))==5*(i+1)).slice(8,11).map(float)
  stroke(x(i,lo),63.1,x(i,hi),63.1,pen:1.03pt+blue)
  for t in (lo,hi){stroke(x(i,t),62.1,x(i,t),64.1,pen:0.86pt+blue)}
  sq(x(i,d),63.1,r:0.89,col:blue,outline:0.24pt+white)
  lab(x(i,2.65),63.1,fix(d,3,signed:true),c:blue,b:"bold",sz:7.65pt,side:right)
  stroke(x(i,-1.2),67.6,x(i,2.77),67.6,pen:0.43pt+hair)
}
