#import "design.typ": *
#import "plotstyle.typ": *
#show: body => chartbase(body,h:104.4)
#let ser=csv("plots/min_curves.csv").slice(1)
#let eff=csv("plots/min_effects.csv").slice(1)
#let col(k)=ser.map(v=>float(v.at(k)))
#let epochs(k,label1,txt,sx,lo,hi,tks) = {
  let x(v)=sx+10.6+(v+60)*68/120
  let y(v)=44.8 - (v - lo)*30.6/(hi - lo)
  ptitle(label1,sx+0.6,9,txt)
  let xs=col(0).map(x)
  for (l,r) in ((-55,-35),(-15,-5),(5,15)) {
    panelrect(x(l),y(hi),x(r)-x(l),y(lo)-y(hi),if l==-55 {fog} else {rgb("#f8efe4")})
  }
  for t in tks {
    lab(x(-60)-1.2,y(t),if k==4 {fix(t,1)} else {str(t)},sz:7.2pt,c:muted,side:right)
    stroke(x(-60),y(t),x(60),y(t),pen:0.32pt+pale)
  }
  for m in (-60,-30,0,30,60) {
    lab(x(m),y(lo)+3.4,sgn(m),sz:7.3pt,c:muted)
    if m==0 {stroke(x(m),y(hi),x(m),y(lo),pen:dash(muted,width:0.52pt))}
  }
  let ys(j)=col(j).map(z=>y(z*100))
  band(xs,ys(k+4),ys(k+5),cool.transparentize(83%))
  band(xs,ys(k+1),ys(k+2),warm.transparentize(82%))
  curve(xs,ys(k+3),1.04pt+cool)
  curve(xs,ys(k),1.1pt+warm)
}
#lab(0.6,2.3,[台站对连边密度（%）],sz:8.35pt,c:muted,side:left)
#stroke(68,2.3,74,2.3,pen:1.25pt+warm)
#lab(75.5,2.3,[扩展相事件],sz:7.6pt,side:left)
#stroke(96,2.3,102,2.3,pen:1.25pt+cool)
#lab(103.5,2.3,[匹配对照],sz:7.6pt,side:left)
#panelrect(122.5,1,4.5,2.6,fog)
#lab(128.3,2.3,[基线期],sz:7.6pt,side:left)
#panelrect(143,1,4.5,2.6,rgb("#f8efe4"))
#lab(149,2.3,[比较期],sz:7.6pt,side:left)
#epochs(4,[a],[增量 ΔH　·　逐分钟变化],0,5,7.1,(5,5.5,6,6.5,7))
#epochs(15,[b],[水平场 H　·　原始水平强度],84,18,28,(18,20,22,24,26,28))
#lab(84,53.4,[相对 SOPHIE 扩展相开始的时间（min）],sz:7.85pt,c:muted)
#stroke(0.6,57.3,165.4,57.3,pen:0.42pt+hair)
#ptitle([c],0.6,62.1,[相对基线的事件与对照之差（百分点）])
#let xrange(v)=44+(v+2)*10.05
#lab(165,62.1,[日期簇自举 95% 区间],sz:7.5pt,c:muted,side:right)
#for t in range(-2,6) {
  let xt=xrange(t)
  stroke(xt,66.6,xt,97,pen:if t==0 {dash(muted,width:0.55pt)} else {0.35pt+pale})
  lab(xt,100.5,sgn(t),sz:7.5pt,c:muted)
}
#let keys = (("PRIMARY_dH_causal_r>=0.7_full2022","ΔH"),("SENS_H_level_causal_r>=0.7","H"))
#for (i,(key,measure)) in keys.enumerate() {
  for (j,(lag,caption)) in (("pre_","−15 至 −5"),("post_","+5 至 +15")).enumerate() {
    let rec=eff.find(z=>z.at(0)==key and z.at(1).starts-with(lag))
    let x1=xrange(float(rec.at(17))*100)
    let x2=xrange(float(rec.at(18))*100)
    let xm=xrange(float(rec.at(14))*100)
    let yy=70.2+15.8*i+7.1*j
    let c=if j==0 {blue} else {rust}
    lab(1.3,yy,measure,sz:8.3pt,b:"bold",side:left)
    lab(40,yy,caption+" min",sz:7.55pt,side:right)
    stroke(x1,yy,x2,yy,pen:1.05pt+c)
    for xx in (x1,x2) {stroke(xx,yy - 0.9,xx,yy+0.9,pen:0.74pt+c)}
    if j==0 {dot(xm,yy,r:0.98,col:c)} else {sq(xm,yy,r:0.87,col:c)}
    let val=fix(float(rec.at(14))*100,2,signed:true)
    let ci="[" + fix(float(rec.at(17))*100,2) + ", " + fix(float(rec.at(18))*100,2) + "]"
    lab(164.8,yy,[#val　#ci],sz:7.9pt,c:c,side:right)
  }
}

