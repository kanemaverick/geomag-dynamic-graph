#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:103.3)
#let ser=csv("plots/hour_curves.csv").slice(1)
#let eff=csv("plots/hour_effects.csv").slice(1)
#let events=csv("plots/hour_events.csv").slice(1).filter(z=>z.at(0)=="dst50_nonoverlap" and z.at(2)=="raw_t70_edge_density")
#let epochs(k,n,txt,sx,lo,hi,tks,scale) = {
  let src=ser.filter(z=>z.at(0)==k)
  let x(v)=sx+10.1+(v+24)*68/48
  let y(v)=43.9 - (v - lo)*29.5/(hi - lo)
  ptitle(n,sx+0.6,9,txt)
  let xs=src.map(z=>x(float(z.at(1))))
  let ys(j)=src.map(z=>y(float(z.at(j))*scale))
  for (l,r) in ((-24,-15),(-3,-1)) {
    panelrect(x(l),y(hi),x(r)-x(l),y(lo)-y(hi),if l==-24 {fog} else {rgb("#f8ebd4")})
  }
  for t in tks {
    lab(x(-24)-1.2,y(t),sgn(t),sz:7.15pt,c:muted,side:right)
    stroke(x(-24),y(t),x(24),y(t),pen:0.32pt+pale)
  }
  if k=="dst" {stroke(x(-24),y(-50),x(24),y(-50),pen:(dash:"dotted",paint:muted,thickness:0.74pt))}
  for m in range(-24,25,step:6) {
    lab(x(m),y(lo)+3.4,sgn(m),sz:7.3pt,c:muted)
    if m==0 {stroke(x(m),y(hi),x(m),y(lo),pen:dash(muted,width:0.55pt))}
  }
  band(xs,ys(12),ys(13),cool.transparentize(82%))
  band(xs,ys(8),ys(9),warm.transparentize(81%))
  curve(xs,ys(10),1.06pt+cool)
  curve(xs,ys(6),1.13pt+warm)
}
#lab(0.6,2.3,[2023–2024 年　49 对事件],sz:8.3pt,c:muted,side:left)
#stroke(62,2.3,68,2.3,pen:1.25pt+warm)
#lab(69.5,2.3,[磁暴],sz:7.75pt,side:left)
#stroke(83,2.3,89,2.3,pen:1.25pt+cool)
#lab(90.5,2.3,[平静对照],sz:7.75pt,side:left)
#panelrect(111,1,4.5,2.6,fog)
#lab(116.8,2.3,[远前期],sz:7.75pt,side:left)
#panelrect(134,1,4.5,2.6,rgb("#f8ebd4"))
#lab(140,2.3,[越线前三小时],sz:7.75pt,side:left)
#epochs("dst",[a],[Dst（nT）],0,-100,10,(-100,-75,-50,-25,0),1)
#epochs("raw_t70_edge_density",[b],[台站对连边密度（%）],84,5,21,(5,10,15,20),100)
#lab(84,52.2,[相对 Dst 首次降至 −50 nT 或更低的时间（h）],sz:7.85pt,c:muted)
#stroke(0.6,55.8,165.4,55.8,pen:0.42pt+hair)
#ptitle([c],0.6,60.6,[逐事件密度差值（百分点）])
#ptitle([d],84.6,60.6,[分磁纬的密度差值（百分点）])
#let x(i)=10.4+i*67/48
#let y(v)=94-(v+15)*27.2/55
#for v in (-10,0,10,20,30,40) {
  lab(x(0)-1.7,y(v),sgn(v),sz:7.1pt,c:muted,side:right)
  stroke(x(0)-0.6,y(v),x(48)+0.6,y(v),pen:if v==0 {0.52pt+muted} else {0.33pt+pale})
}
#for (i,z) in events.enumerate() {
  let d=100*float(z.at(9))
  let c=if z.at(1)=="37" {rust} else if d >= 0 {teal} else {rgb("#8aa2ae")}
  panelrect(x(i)-0.51,calc.min(y(0),y(d)),1.02,calc.abs(y(d)-y(0)),c)
}
#for n in (1,12,24,36,49) {lab(x(n - 1),97.1,str(n),sz:7.2pt,c:muted)}
#lab(44,101.4,[事件序号（按时间排序）],sz:7.5pt,c:muted)
#lab(x(35)+1.4,y(30)-2.3,[5 月 10 日],sz:7.05pt,c:rust,side:left)
#let xm(v)=104.5+(v+5)*57/22
#for t in (-5,0,5,10,15) {
  let xt=xm(t)
  stroke(xt,65.5,xt,94.8,pen:if t==0 {dash(muted,width:0.55pt)} else {0.35pt+pale})
  lab(xt,97.1,sgn(t),sz:7.15pt,c:muted)
}
#for (i,(suffix,txt)) in (("edge_density","全部"),("density_hh","高—高"),("density_ll","低—低"),("cross_lat_norm_density","高—低")).enumerate() {
  let yy=68.4+7.72*i
  lab(101.5,yy,txt,sz:7.7pt,side:right)
  for (j,grp) in ("dst50_nonoverlap","dst50_nonoverlap_vs_at_risk").enumerate() {
    let rec=eff.find(z=>z.at(0)==grp and z.at(1)=="raw_t70_"+suffix)
    let cy=yy - 1.35 + 2.7*j
    let c=if j==0 {cool} else {rust}
    let px(k)=xm(float(rec.at(k))*100)
    stroke(px(19),cy,px(20),cy,pen:0.96pt+c)
    for xx in (px(19),px(20)) {stroke(xx,cy - 0.55,xx,cy+0.55,pen:0.72pt+c)}
    if j==0 {dot(px(17),cy,r:0.9,col:c)} else {sq(px(17),cy,r:0.77,col:c)}
  }
}
#dot(107.5,101.2,r:0.85,col:cool)
#lab(109.6,101.2,[平静对照],sz:7.35pt,side:left)
#sq(133,101.2,r:0.75,col:rust)
#lab(135.2,101.2,[风险对照],sz:7.35pt,side:left)

