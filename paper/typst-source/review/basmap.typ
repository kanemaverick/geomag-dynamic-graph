#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:92)
#let st=csv("plots/polar_coverage.csv").slice(1).filter(r=>r.at(1)=="selected")
#let yr=csv("plots/polar_split.csv").slice(4)
#let om=csv("plots/polar_omni.csv").slice(1)
#assert(st.len()==68 and yr.len()==12 and om.len()==12)
#let cx=37.9
#let cy=41.35
#let rad(d)=(90 - d)*0.70
#let cat(p)=if p <= 0 {0} else if p < 0.5 {1} else if p < 0.9 {2} else {3}
#let cols=(rgb("#828d93"),rgb("#c57348"),teal,blue)
#let pos(la,phi)=(cx+rad(la)*calc.sin(phi*1deg),cy+rad(la)*calc.cos(phi*1deg))
#let point(x,y,g)={
  let c=cols.at(g)
  if g==0 {
    stroke(x - 0.85,y - 0.85,x+0.85,y+0.85,pen:0.85pt+c)
    stroke(x - 0.85,y+0.85,x+0.85,y - 0.85,pen:0.85pt+c)
  } else if g==1 {
    sq(x,y,r:0.92,col:c,outline:0.35pt+white)
  } else if g==2 {
    dot(x,y,r:0.96,col:white,outline:0.85pt+c)
  } else {
    dot(x,y,r:1.14,col:c,outline:0.35pt+white)
  }
}
#ptitle("a",1,3.5,[贡献站的准偶极坐标与测试覆盖])
#for a in (0,45,90,135){
  let p=pos(49,a)
  let q=pos(49,a+180)
  stroke(p.at(0),p.at(1),q.at(0),q.at(1),pen:0.34pt+pale)
}
#for z in (80,70,60,49){
  let r=rad(z)
  at(cx - r,cy - r,circle(radius:r*u,stroke:(if z==49 {0.57pt+hair}else{0.39pt+hair}),fill:none))
}
#for (an,m) in ((0,[0 h]),(90,[+6 h]),(-90,[−6 h]),(180,[±12 h])){
  let (x,y)=pos(if calc.abs(an)==90 {42} else {44.8},an)
  lab(x,y,m,sz:7.0pt,c:muted)
}
#for la in (80,70,60,49) {
  let (x,y)=pos(la,113)
  panelrect(x - 2.9,y - 1.52,5.5,3.04,white)
  lab(x,y,[#la°],sz:6.55pt,c:muted)
}
#for row in st{
  let p=pos(float(row.at(19)),float(row.at(20)))
  point(..p,cat(float(row.at(6))/26304))
}
#for (j,txt) in ([无观测],[不足 50%],[50–\<90%],[≥90%]).enumerate(){
  let x=(3.8,21.9,42.06,60.5).at(j)
  point(x,80,j)
  lab(x+2,80,txt,sz:7.1pt,c:muted,side:left)
}
#lab(37.7,88,[角向为 MLT 相对 UT 的训练期平均时差],sz:7.3pt,c:muted)
#ptitle("b",78.4,3.5,[逐小时的有效站数及年度最低 Dst])
#let x(k)=93.5+1.22*(k - 25)
#let y(i)=18.8+i*4.94
#lab(80.3,11.2,[年份],sz:7.3pt,c:muted,side:left)
#lab(163.9,11.2,[Dst (nT)],sz:7.25pt,c:muted,side:right)
#for k in (30,40,50,60){
  lab(x(k),11.2,str(k),sz:7.32pt,c:muted)
  stroke(x(k),14.4,x(k),76.1,pen:0.35pt+pale)
}
#for j in (7.5,8.5){stroke(78.7,y(j),164.5,y(j),pen:0.45pt+hair)}
#for (i,row) in yr.enumerate(){
  let tone=if i < 8 {blue} else if i==8 {rust} else {teal}
  assert(om.at(i).first()==row.first())
  lab(80.1,y(i),row.first(),sz:7.55pt,c:tone,side:left)
  let a=int(row.at(8))
  let b=int(row.at(11))
  let c=float(row.at(10))
  stroke(x(a),y(i),x(b),y(i),pen:1.05pt+tone.lighten(46%))
  dot(x(c),y(i),r:1.1,col:tone,outline:0.23pt+white)
  lab(163.1,y(i),fix(float(om.at(i).at(15)),0),sz:7.7pt,side:right,c:ink)
}
#for (i,v) in ((0,[训练]),(1,[验证]),(2,[测试])){
  let a=98+i*17.6
  let tone=(blue,rust,teal).at(i)
  stroke(a,80,a+5,80,pen:1.05pt+tone.lighten(46%))
  dot(a+2.5,80,r:1,col:tone)
  lab(a+6.6,80,v,side:left,c:tone,sz:7.15pt)
}
#lab(121.8,88,[线段为年度范围，圆点为该年均值],sz:7.3pt,c:muted)
