#import "design.typ": *
#import "plotstyle.typ": *
#show: d=>chartbase(d,h:86)
#let logs=csv("plots/window_alerts.csv").slice(1)
#let may=logs.find(r=>r.at(18)=="1")
#assert(logs.len()==128 and may.at(2)=="2024-05-10T18:00:00Z")
#assert(logs.all(r=>calc.abs(float(r.at(28)) - float(r.at(29)) - float(r.at(30)) - float(r.at(31))) < 1e-12))
#let n=logs.filter(r=>r.at(3)=="hit").len()
#assert(n==11)
#ptitle("a",0.4,4,[5 月 10 日 18 时的四个窗口])
#ptitle("b",78.2,4,[128 次警报的两端贡献])
#lab(1.5,13,[观测所属时段末（UTC）],sz:7.3pt,c:muted,side:left)
#lab(70.3,13,[边数],sz:7.3pt,c:muted,side:right)
#let x=19.7
#let w=3.08
#for key in (0,6,12){
 lab(x+(key+0.5)*w,20,if key==0{"06"}else if key==1{"07"}else{str(key+6)},sz:6.85pt,c:muted)
}
#for i in range(4){
 let y=26+i*11.7
 let labelname=("旧窗","核心","并集","新窗").at(i)
 let b=may.at((12,14,15,13).at(i))
 lab(1.6,y,labelname,sz:7.9pt,side:left,b:"medium")
 for k in range(13){
   let z=if k==0{if i in (0,2){rust}else{none}}else if k==12{if i in (2,3){teal}else{none}}else{rgb("#97b5c4")}
   if z!=none{panelrect(x+k*w,y - 2.54,w - 0.25,5.08,z)}else{panelrect(x+k*w,y - 2.54,w - 0.25,5.08,fog)}
 }
 lab(70.6,y,b,sz:8pt,c:ink,side:right,b:"bold")
 if i < 3{stroke(1.7,y+5.8,70.3,y+5.8,pen:0.34pt+pale)}
}
#for (i,t) in ("移出","共用","进入").enumerate(){
 let xx=6+i*22.5
 sq(xx,72.8,r:1.25,col:(rust,rgb("#97b5c4"),teal).at(i))
 lab(xx+3.1,72.8,t,sz:7.55pt,side:left)
}
#lab(35.5,81.4,[903 对台站　·　净增 304 条正边],sz:7.6pt,c:muted)
#let xp(r)=87+(r+2)*1.79
#let yp(r)=68 - (r+2)*4
#for j in (0,2,4,6,8,10){
 stroke(xp(-2),yp(j),xp(40),yp(j),pen:if j==0{0.62pt+hair}else{0.4pt+pale})
 lab(xp(-2) - 1.7,yp(j),str(j),sz:7.1pt,side:right,c:muted)
}
#for j in (0,10,20,30,40){
 stroke(xp(j),yp(-2),xp(j),yp(11),pen:if j==0{0.62pt+hair}else{0.4pt+pale})
 lab(xp(j),yp(-2)+4,str(j),sz:7.1pt,c:muted)
}
#stroke(xp(-2),yp(-2),xp(40),yp(-2),pen:0.49pt+muted)
#stroke(xp(-2),yp(-2),xp(-2),yp(11),pen:0.49pt+muted)
#stroke(xp(-2),yp(-2),xp(11),yp(11),pen:dash(muted,width:0.6pt))
#lab(xp(12),yp(10.2),[$I=O$],side:left,c:muted,sz:7.4pt)
#lab(87,11.5,[移出 $O$（百分点）],sz:7.25pt,side:left)
#dot(122.7,11.5,r:0.88,col:rgb("#96a9b2"))
#lab(125.1,11.5,[虚警 117],sz:7.3pt,c:muted,side:left)
#sq(145,11.5,r:0.92,col:rust)
#lab(147.4,11.5,[命中 11],sz:7.3pt,side:left)
#for l in logs.sorted(key:r=>r.at(3)){
  let hit=l.at(3)=="hit"
  let xx=xp(float(l.at(29))*100)
  let yy=yp(float(l.at(30))*100)
  if hit{sq(xx,yy,r:1.08,col:rust,outline:0.29pt+white)}
  else{dot(xx,yy,r:0.84,col:rgb("#597d93aa"),outline:0.19pt+white)}
  if l.at(18)=="1"{
    dot(xx,yy,r:1.99,col:none,outline:0.58pt+teal)
    stroke(xx - 1.8,yy - 1,xx - 7.7,yy - 5.5,pen:0.5pt+teal)
    lab(xx - 8.3,yy - 6.2,[5 月 10 日],side:right,sz:7.1pt,c:teal)
  }
}
#lab(125,81.4,[进入 $I$（百分点）],sz:7.6pt)

