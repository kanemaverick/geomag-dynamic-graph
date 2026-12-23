#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:77)
#ptitle("a",0.5,4,[查全率与查准率])
#ptitle("b",85,4,[概率校准])
#let arr=csv("plots/risk_pr.csv").slice(1)
#let bins=csv("plots/calibration_bins.csv").slice(1)
#let labels=csv("plots/risk_scores.csv").slice(1)
#let y(x)=62.5-x*44
#let x1(x)=11.4+66*x
#let x2(x)=96.4+64*x
#let capfont=6.8pt
#for (k,x,title) in ((0,x1,[查准率（%）]),(1,x2,[实测频率（%）])){
  for z in (0,0.25,0.5,0.75,1){
    stroke(x(z),y(0),x(z),y(1),pen:if z==0 {0.55pt+muted}else{0.36pt+pale})
    stroke(x(0),y(z),x(1),y(z),pen:if z==0 {0.55pt+muted}else{0.36pt+pale})
    lab(x(0)-1.6,y(z),str(int(z*100)),sz:capfont,c:muted,side:right)
    lab(x(z),66.2,str(int(100*z)),sz:capfont,c:muted)
  }
  lab(x(0)-7.2,12,title,sz:7.6pt,side:left)
  lab(x(0.5),73.2,if k==0 {[查全率（%）]}else{[平均预报概率（%）]},sz:8pt)
}
#stroke(x2(0),y(0),x2(1),y(1),pen:dash(muted,width:0.7pt))
#for (j,c,kind) in ((1,teal,"B"),(2,rust,"C")){
  let mm="logreg_"+kind
  let col=arr.map(r=>(float(r.at(j)),int(r.at(0)))).sorted(key:v=>v.first()).rev()
  assert(col.len()==15093)
  let pos=col.enumerate().filter(w=>w.last().last()==1).map(w=>w.first()+1)
  assert(pos.len()==149)
  let prec=pos.enumerate().map(((k,r))=>(k+1)/r)
  let ap=prec.sum()/149
  assert(calc.abs(ap - float(labels.find(a=>a.at(0)=="test" and a.at(1)==mm).at(8))) < 1e-7)
  let pen=if j==1 {0.95pt+c} else {0.79pt+c}
  let before=prec.first()
  for (i,q) in prec.enumerate(){
    let xx=x1(i/149)
    stroke(xx,y(before),xx,y(q),pen:pen)
    stroke(xx,y(q),x1((i+1)/149),y(q),pen:pen)
    before=q
  }
  stroke(x1(1),y(before),x1(1),y(149/15093),pen:pen)
  let entries=bins.filter(b=>b.at(0)=="test" and b.at(1)==mm and int(b.at(5))>0)
  let mark(xx,yy)=if j==1 {dot(xx,yy,r:1.04,col:c,outline:0.28pt+white)} else {sq(xx,yy,r:0.86,col:c,outline:0.32pt+white)}
  let yy=12
  let x=32+(j - 1)*24.6
  stroke(x,yy,x+4,yy,pen:1pt+c)
  lab(x+5.6,yy,[#kind　#fix(ap,3)],c:c,sz:7.8pt,side:left,b:"medium")
  for row in entries{
    let p=float(row.at(7))
    let obs=float(row.at(8))
    mark(x2(p),y(obs))
  }
  let sx=121+(j - 1)*21
  mark(sx,yy)
  lab(sx+2.8,yy,if j==1 {[B 振幅]}else{[C 加拓扑]},c:c,sz:7.7pt,side:left)
}
#lab(97.7,24,[高估区在虚线下方],sz:7.15pt,c:muted,side:left)
