#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:83.5)
#import "geo.typ": continent
#let stations=csv("plots/stations.csv").slice(1)
#let coverage=csv("plots/coverage.csv").last()
#let w=109.7
#let x(v)=8.4+(v+180)*w/360
#let y(v)=9.6+(90 - v)*w/360
#ptitle([a],0.6,3.1,[入选台站在测试期的可用率])
#ptitle([b],121,3.1,[全网逐年可用率])
#continent(x(-180),y(90),w)
#for lat in (-60,-30,0,30,60) {
  stroke(x(-180),y(lat),x(180),y(lat),pen:0.33pt+rgb("#c8d7dc"))
  lab(x(-180)-1.15,y(lat),sgn(lat)+"°",sz:6.85pt,c:muted,side:right)
}
#for lon in range(-180,181,step:60) {
  stroke(x(lon),y(-90),x(lon),y(90),pen:0.28pt+rgb("#ccdade"))
  lab(x(lon),y(-90)+3.3,sgn(lon)+"°",sz:6.95pt,c:muted)
}
#for lat in (90,-90) {stroke(x(-180),y(lat),x(180),y(lat),pen:0.35pt+hair)}
#let latp=80.589469deg
#let lonp=-72.67971deg
#let eq(v)=calc.atan(-calc.cos(v*1deg - lonp)/calc.tan(latp))/1deg
#for lon in range(-180,180,step:8) {stroke(x(lon),y(eq(lon)),x(lon+5),y(eq(lon+5)),pen:0.66pt+cool)}
#let legend(k,xx,yy) = {
  if k==0 {dot(xx,yy,r:1.12,col:teal,outline:0.4pt+white)}
  else if k==1 {sq(xx,yy,r:0.94,col:warm,outline:0.4pt+white)}
  else {dot(xx,yy,r:0.87,col:white,outline:0.67pt+muted)}
}
#for rec in stations {
  let pct=float(rec.at(11))
  legend(if pct>=0.9 {0} else if pct>0 {1} else {2},x(float(rec.at(3))),y(float(rec.at(2))))
}
#for (k,(xx,key)) in ((5.2,"≥90%（39 站）"),(44.2,"0 至 90% 之间（18 站）"),(95,"无数据（11 站）")).enumerate() {
  legend(k,xx,77.6)
  lab(xx+2.5,77.6,key,sz:7.6pt,side:left)
}
#stroke(134,77.6,137,77.6,pen:0.68pt+cool)
#stroke(138,77.6,141,77.6,pen:0.68pt+cool)
#lab(143,77.6,[磁赤道],sz:7.5pt,side:left)
#let xx(p)=132.2+p*0.233
#for (i,row) in coverage.slice(1,14).enumerate(){
  let cy=11.2+4.28*i
  let val=float(row)*100
  lab(130.5,cy,str(2012+i),sz:7.15pt,side:right)
  panelrect(xx(0),cy - 1.15,xx(100)-xx(0),2.3,fog)
  let cc=if i < 10 {teal} else if i==10 {cool} else {warm}
  panelrect(xx(0),cy - 1.15,xx(val)-xx(0),2.3,cc)
  lab(165.2,cy,fix(val,1),sz:7.27pt,c:cc,side:right)
}
#lab(145.8,67.8,[可用站小时占比（%）],sz:7.25pt,c:muted)

