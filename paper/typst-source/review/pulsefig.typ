#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:128.5)
#let ser=csv("plots/pulse_epoch_curves.csv").slice(1)
#let samples=json("plots/pulse_snapshot_event01.json")
#let col(k)=ser.map(r=>float(r.at(k)))
#let epochs(left0) = {
  let u0=if left0 {0} else {83.6}
  let x(t)=u0+8+(t+15)*1.77
  let y(v)=46 - v * (if left0 {3.55} else {1.76})
  let xs=col(0).map(x)
  ptitle(if left0 {"a"} else {"b"},u0+0.3,3.4,if left0 {[太阳风动压（nPa）]} else {[高纬台站边密度（%）]})
  for (l,r) in ((-10,-5),(3,8)) {
    panelrect(x(l),10.8,x(r)-x(l),35.2,if l < 0 {fog} else {rgb("#faeee4")})
  }
  for t in (if left0 {(0,2,4,6,8)} else {(0,5,10,15,20)}) {
    stroke(x(-15),y(t),x(25),y(t),pen:0.35pt+pale)
    lab(x(-15)-1.45,y(t),str(t),sz:7.3pt,c:muted,side:right)
  }
  for t in (-15,-10,-5,0,5,10,15,20,25) {
    lab(x(t),49.5,sgn(t),sz:7.0pt,c:muted)
    stroke(x(t),y(0),x(t),y(0)+0.8,pen:0.44pt+hair)
  }
  if left0 {
    band(xs,col(2).map(y),col(3).map(y),rgb("#86b9b987"))
    curve(xs,col(1).map(y),1.16pt+teal)
    lab(8,8,[中位数与四分位距],sz:7.1pt,c:teal,side:left)
  } else {
    for (k,tone,x0,name) in ((6,blue,91.6,[原始差分]),(18,rust,116.8,[去中位数]),(50,rgb("#6e7f82"),142.5,[移位])) {
      let pen=if k==50 {dash(tone,width:0.95pt)} else {1.06pt+tone}
      curve(xs,col(k).map(v=>y(100*v)),pen)
      stroke(x0,8,x0+4.5,8,pen:pen)
      lab(x0+5.5,8,name,sz:7.15pt,c:tone,side:left)
    }
  }
  stroke(x(0),10.8,x(0),46,pen:dash(muted))
  stroke(x(-15),46,x(25),46,pen:0.5pt+muted)
  lab(x(5),54.4,[距目录脉冲时刻（min）],sz:7.8pt,c:muted)
}
#epochs(true)
#epochs(false)
#let polar(n,x0,ss) = {
  let y0=94.2
  let rad(phi)=(90 - phi)*0.79
  let before=ss.tau_min < 0
  let tone=if before {blue} else {rust}
  let loc(mlt,lat)={
    let a=mlt*15deg
    let r=rad(lat)
    (x0+r*calc.sin(a),y0+r*calc.cos(a))
  }
  ptitle(n,x0 - 40.1,61.3,if before {[冲击前 7 分钟]} else {[冲击后 5 分钟]})
  lab(x0+36.7,61.3,[#ss.n_edges_r07 条边　#fix(100*ss.density_r07,2)%],c:tone,b:"bold",side:right)
  let st=samples.stations.map(v=>loc(v.mlt_t0,v.mlat))
  let vals=range(st.len()).map(i=>0)
  for phi in (58,70,80){
    let rr=rad(phi)
    at(x0 - rr,y0 - rr,circle(radius:rr*1mm,stroke:(if phi==58 {0.46pt+hair} else {dash(hair,width:0.4pt)}),fill:(if phi==58 {rgb("#f9fbfc")} else {none})))
  }
  for t in range(0,24,step:3) {
    let end=loc(t,58)
    stroke(x0,y0,end.first(),end.last(),pen:0.35pt+pale)
    let a=loc(t,if t==0 or t==12 {54.7} else {52.8})
    lab(a.first(),a.last(),if t==12 {"12 MLT"} else {if t < 10 {"0"+str(t)} else {str(t)}},sz:7.15pt,c:muted)
  }
  for edge in ss.edges {
    let (i,j,c)=edge
    let (ax,ay)=st.at(i)
    let (bx,by)=st.at(j)
    vals.at(i)+=1
    vals.at(j)+=1
    stroke(ax,ay,bx,by,pen:(0.235pt+0.23pt*(c - 0.7)/0.3)+(if before {rgb("#235a8578")} else {rgb("#ae47285e")}))
  }
  for (i,pt) in st.enumerate(){
    dot(pt.at(0),pt.at(1),r:0.50+0.102*calc.sqrt(vals.at(i)),col:if vals.at(i) > 0 {tone} else {muted},outline:0.25pt+white)
  }
}
#polar("c",40.6,samples.pre_snapshot)
#polar("d",124.4,samples.post_snapshot)
#lab(83,126.1,[2011 年 2 月 18 日 01:30 UTC　·　80 站　·　磁纬由外向内为 58°、70°、80°，圆心为磁北极],sz:7.4pt,c:muted)
