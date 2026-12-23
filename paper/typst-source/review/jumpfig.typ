#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:75)
#let p=csv("plots/pair_peaks.csv").slice(1)
#let t=csv("plots/jumps.csv").slice(1).filter(row=>row.first()=="test_2023_2024")
#let q=100*float(t.first().at(2))
#assert(p.len()==49 and t.len()==4)
#ptitle("a",0.9,4.3,[三个小时内的最大增量])
#ptitle("b",86.4,4.3,[逐时发报的结果])
#let x(a)=10+(a+2)*3.76
#let y(b)=59.4-b*0.80
#let x2(v)=110.8+v*0.235
#lab(1.1,10.7,[达到给定值的场次],sz:7.25pt,c:muted,side:left)
#for (n,c,j) in (([事件],teal,0),([风险],rust,1),([平静],blue,2)){
  let a=33.7+j*16.6
  stroke(a,10.7,a+4.25,10.7,pen:if j==1 {dash(c,width:1.05pt)}else{1.08pt+c})
  lab(a+5.7,10.7,n,sz:7.2pt,c:c,side:left)
}
#for k in (0,10,20,30,40,50){
  stroke(x(-2),y(k),x(16),y(k),pen:if k==0 {0.6pt+muted}else{0.35pt+pale})
  lab(7.9,y(k),str(k),sz:7pt,c:muted,side:right)
}
#for k in (-2,0,4,8,12,16){
  stroke(x(k),y(0),x(k),y(0)+1.6,pen:0.5pt+muted)
  lab(x(k),64.3,sgn(k),sz:7.1pt,c:muted)
}
#stroke(x(q),17.6,x(q),y(0),pen:dash(muted,width:0.7pt))
#lab(x(q)+2,17.8,[训练阈值 #fix(q,2)],sz:7.3pt,c:muted,side:left)
#for (j,c,k) in ((13,blue,0),(21,rust,1),(6,teal,2)){
  let arr=p.map(a=>100*float(a.at(j))).sorted()
  let arm=if k==1 {dash(c,width:1.05pt)} else {1pt+c}
  let xx=x(-2)
  let n=arr.len()
  for a in arr{
    if a <= 16 {
      stroke(xx,y(n),x(a),y(n),pen:arm)
      stroke(x(a),y(n),x(a),y(n - 1),pen:arm)
      n -= 1
      xx=x(a)
    }
  }
  stroke(xx,y(n),x(16),y(n),pen:arm)
  let nstar=arr.filter(a=>a >= q).len()
  dot(x(q),y(nstar),r:1.05,col:c,outline:0.28pt+white)
}
#lab(43,71.0,[密度最大增量（百分点）],sz:8pt)
#for (k,c,tag) in ((0,teal,[命中]),(1,rgb("#e4ad90"),[虚警])){
  let a=112.2+k*17.9
  panelrect(a,9.2,4.6,3,c)
  lab(a+6,10.65,tag,sz:7.6pt,side:left)
}
#lab(165,10.65,[中 / 虚],sz:7.4pt,side:right,c:muted)
#for a in (0,50,100,150){
  stroke(x2(a),17.1,x2(a),59.4,pen:if a==0 {0.65pt+muted} else {0.37pt+pale})
  lab(x2(a),64.3,str(a),sz:7.15pt,c:muted)
}
#for (i,row) in t.enumerate(){
  let a=int(row.at(7))
  let b=int(row.at(9))
  let xend=x2(a+b)
  let yy=22.6+i*10.35
  assert(a+b==int(row.at(6)))
  lab(109.1,yy,("密度突增","密度水平","残差突增","振幅").at(i),sz:7.85pt,c:if i==0{teal}else{ink},b:if i==0{"bold"}else{"regular"},side:right)
  panelrect(x2(0),yy - 2.7,x2(a)-x2(0),5.4,teal)
  panelrect(x2(a),yy - 2.7,xend - x2(a),5.4,rgb("#e6b196"))
  lab(165,yy,[#a / #b],sz:7.3pt,side:right)
}
 #lab(131,71,[发报次数],sz:8pt)
