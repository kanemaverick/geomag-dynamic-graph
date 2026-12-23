#import "design.typ": *
#import "plotstyle.typ": *
#import "geo.typ": continent
#show: body=>chartbase(body,h:113.4)
#let ndata=csv("plots/snapshot_nodes.csv").slice(1)
#let edges=csv("plots/snapshot_edges.csv").slice(1)
#let sums=csv("plots/snapshot_summary.csv").slice(1)
#let w=79.8
#let panel(i,k,ttl,u0,v0)={
  let nodes=ndata.filter(r=>r.at(0)==k and r.at(6)=="True")
  let row=sums.find(z=>z.at(0)==k)
  let x(lon)=u0+(180+lon)*w/360
  let y(lat)=v0+5.9+(90 - lat)*w/360
  let coords=(:)
  for r in nodes {coords.insert(r.at(5),(float(r.at(9)),float(r.at(8))))}
  ptitle(i,u0+0.4,v0+2.3,ttl)
  let dst=sgn(int(float(row.at(5))))
  lab(u0+w - 0.2,v0+2.3,([Dst #dst nT]),sz:7.9pt,c:blue,b:"bold",side:right)
  panelrect(u0,v0+5.9,w,w/2,rgb("#f9fbfb"))
  continent(u0,v0+5.9,w,landcolor:rgb("#e1e9ec"),coast:rgb("#c5d2d6"))
  for lat in (-60,0,60) {stroke(x(-180),y(lat),x(180),y(lat),pen:0.28pt+rgb("#ccd7dc"))}
  for lon in (-120,-60,0,60,120) {stroke(x(lon),y(-90),x(lon),y(90),pen:0.24pt+rgb("#d2dbdf"))}
  let here=edges.filter(z=>z.at(0)==k)
  for isHL in ("False","True"){
    let pen=if isHL=="True" {0.55pt+rust.transparentize(25%)} else {0.32pt+blue.transparentize(76%)}
    for e in here.filter(z=>z.at(8)==isHL){
      let (aa,bb)= (coords.at(e.at(5)),coords.at(e.at(6)))
      let (l,r)=if aa.at(0) < bb.at(0) {(aa,bb)} else {(bb,aa)}
      let (a,b,c,d)=(l.at(0),l.at(1),r.at(0),r.at(1))
      if c - a > 180 {
        let v=d+(b - d)*(180 - c)/(360 - c+a)
        stroke(x(a),y(b),x(-180),y(v),pen:pen)
        stroke(x(180),y(v),x(c),y(d),pen:pen)
      } else {stroke(x(a),y(b),x(c),y(d),pen:pen)}
    }
  }
  for p in nodes{
    let (lon,lat)=coords.at(p.at(5))
    let m=calc.abs(float(p.at(10)))
    let c=if m>=60 {rust} else if m < 40 {teal} else {ink}
    dot(x(lon),y(lat),r:calc.sqrt(0.47+0.041*float(p.at(7))),col:c,outline:0.35pt+white)
  }
  let qty=row.at(6)
  let degree=row.at(10)
  let denom=row.at(9)
  let density=fix(100*float(row.at(11)),1)
  let cross=row.at(13)
  lab(u0+0.5,v0+49.2,[#qty 站　#degree / #denom 对连边　跨纬 #cross 条],sz:7.45pt,side:left,c:muted)
  lab(u0+w - 0.2,v0+49.2,[密度 #density%],sz:7.55pt,b:"bold",side:right)
}
#panel([a],"S1",[5 月 9 日 20 时　参考时刻],0.4,0.0)
#panel([b],"S2",[5 月 10 日 18 时　越线前 2 小时],85.8,0.0)
#panel([c],"S3",[5 月 11 日 03 时　谷值],0.4,54.1)
#panel([d],"S4",[5 月 12 日 03 时　谷值后 24 小时],85.8,54.1)
#for (x,c,t) in ((6,rust,"高纬"),(25,ink,"中纬"),(44,teal,"低纬")){
  dot(x,110.5,r:0.9,col:c)
  lab(x+2.6,110.5,t,sz:7.65pt,side:left)
}
#stroke(60,110.5,67,110.5,pen:0.8pt+rust)
#lab(69,110.5,[高低纬间],sz:7.65pt,side:left)
#stroke(91,110.5,98,110.5,pen:0.65pt+cool)
#lab(100,110.5,[其他连边],sz:7.65pt,side:left)
#lab(164.7,110.5,[UTC　·　小时末],sz:7.55pt,c:muted,side:right)

