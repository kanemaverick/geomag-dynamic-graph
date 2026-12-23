#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:105)
#let polar=csv("plots/mlat_mlt_grid_attention.csv").slice(1)
#let diag=csv("plots/occlusion_per_timestamp.csv").slice(1)
#let areas=csv("plots/region_enrichment_summary.csv").slice(1)
#let shade(q)={
  let a=calc.min(1,calc.abs(q)/1.4)
  let col=if q < 0 {(35,89,136)}else{(171,62,26)}
  let part(i)=calc.round(247*(1 - a)+a*col.at(i))
  rgb(int(part(0)),int(part(1)),int(part(2)))
}
#let cx=39.7
#let cy=46.8
#let cd(v)=(90 - v)*0.355
#let pos(h,v)={
  let ang=15deg*h
  ((cx+cd(v)*calc.sin(ang))*u,(cy+cd(v)*calc.cos(ang))*u)
}
#ptitle("a",0.65,3.1,[磁纬与磁地方时的权重变化])
#for row in polar{
  let l=float(row.at(1))
  let h=float(row.at(2))
  let t=int(row.at(3))*2
  let a=range(17).map(n=>pos(t+n/8,l))
  let b=range(17).rev().map(n=>pos(t+n/8,h))
  let c=shade(100*float(row.at(12)))
  at(0,0,polygon(..(a+b),fill:c,stroke:0.48pt+white))
}
#for (i,phi) in (0,20,40,55,65,75).enumerate(){
  let rr=cd(phi)
  let w=if i >= 4 {0.55pt+ink} else {0.32pt+hair}
  at(cx - rr,cy - rr,circle(radius:rr*u,stroke:w))
}
#for t in range(0,24,step:3) {
  let ll=if t==12 {[12 MLT]} else {if t==0 {[00]} else {if t < 10 {"0"+str(t)} else {str(t)}}}
  let p=pos(t,if t==0 or t==12 {-9.5} else {-12})
  lab(p.first()/u,p.last()/u,ll,sz:7.3pt,c:muted)
}
#for i in range(112){
  panelrect(11+i*0.51,88.7,0.53,2.8,shade((i - 55.5)/55.5*1.4))
}
#for ix in range(5) {
  lab(11+ix*14.28,95.0,fix(-1.4+ix*0.7,1,signed:true),sz:7pt,c:muted)
}
#lab(cx,101,[单站超额权重之差（百分点）],sz:7.75pt)
#ptitle("b",83.4,3.1,[区域总权重变化（百分点）])
#let fx(q)=118+(q+5.8)*4.83
#let fy(j)=11.6+j*7.2
#for q in (-5,-3,-1,0,1,3) {
  stroke(fx(q),7.8,fx(q),36.7,pen:if q==0 {0.73pt+muted} else {0.32pt+pale})
  lab(fx(q),39.7,sgn(q),sz:6.9pt,c:muted)
}
#for (i,k) in (0,1,4,3).enumerate(){
  let r=areas.at(k)
  let (q,lo,hi)=r.slice(22,25).map(z=>100*float(z))
  let col=if q < 0 {blue}else{rust}
  lab(84.1,fy(i),("极光带","夜侧极光带","整个夜侧","磁纬低于 50°").at(i),sz:7.8pt,side:left)
  stroke(fx(lo),fy(i),fx(hi),fy(i),pen:1.1pt+col)
  for v in (lo,hi){stroke(fx(v),fy(i)-0.93,fx(v),fy(i)+0.93,pen:0.75pt+col)}
  dot(fx(q),fy(i),r:1.16,col:col,outline:0.3pt+white)
}
#stroke(fx(-5.8),36.7,fx(3.95),36.7,pen:0.41pt+muted)
#ptitle("c",83.4,49.2,[逐事件遮挡后的平均绝对变化（nT）])
#let pairs=diag.map(q=>q.first()).dedup().map(id=>{
  let r=diag.filter(z=>z.first()==id)
  assert(r.len()==2)
  (7,9).map(k=>r.map(s=>float(s.at(k))).sum()/2)
}).sorted(key:v=>v.first())
#let ex(n)=94.6+n*1.415
#let ey(val)=92.8 - val*12
#for q in (0,1,2,3){
  lab(ex(0)-1.75,ey(q),str(q),side:right,sz:7.3pt,c:muted)
  stroke(ex(0),ey(q),ex(48),ey(q),pen:0.32pt+pale)
}
#for (i,duo) in pairs.enumerate(){
  let (t,v)=duo
  stroke(ex(i),ey(t),ex(i),ey(v),pen:0.63pt+hair)
  dot(ex(i),ey(t),r:0.72,col:rust)
  dot(ex(i),ey(v),r:0.60,col:blue)
}
#for (i,desc) in (("最高权重站",rust),("全站平均",blue)).enumerate(){
  dot(96,62.3+i*5.1,r:0.73,col:desc.last())
  lab(98.4,62.3+i*5.1,desc.first(),sz:7.3pt,c:desc.last(),side:left)
}
#lab(127.5,100.8,[49 次越线事件，按最高权重站的影响排列],sz:7.7pt,c:muted)
