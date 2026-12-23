#import "design.typ": *
#import "plotstyle.typ": *
#import "metrics.typ": names, tags
#show: body=>chartbase(body,h:52)
#let t=csv("plots/lead_events.csv")
#let rows=t.slice(1).filter(r=>r.at(0)=="merge24")
#let ltones=(rgb("#ebedef"),rgb("#e0a27d"),rgb("#5fb4b1"),rgb("#07567b"))
#let order=(8,5,6,7,4,3,2,1)
#let dy=3.86
#let dx=1.995
#let y(k)=14.75+k*dy
#for (j,subj) in ("漏报","起点发报","提前 1 小时","提前 2 小时").enumerate(){
  let a=(24,46,71.1,99.5).at(j)
  panelrect(a,1.8,4.4,2.55,ltones.at(j))
  lab(a+5.9,3.03,subj,sz:7.45pt,c:muted,side:left)
}
#at(128.6,1.52,rect(width:4.1mm,height:3mm,stroke:0.62pt+rust,fill:none))
#lab(134.35,3.03,[仅动态图命中],sz:7.45pt,c:muted,side:left)
#for (r,i) in order.enumerate(){
  lab(22.2,y(r)+dy/2,names.at(i),sz:7.62pt,c:if r==0 {teal} else {ink},b:if r==0 {"bold"} else {"regular"},side:right)
}
#for (q,x0,ttl) in ((-50,24,[−50 nT　50 场]),(-100,129.2,[−100 nT　17 场])){
  let sample=rows.filter(r=>int(r.at(1))==q)
  let n=sample.len()
  assert(n==(if q == -50 {50}else{17}))
  let x(j)=x0+dx*j
  let nl=sample.filter(r=>r.at(3).starts-with("2023")).len()
  lab(x0,10,ttl,sz:8.25pt,c:ink,b:"bold",side:left)
  if q == -50 {
    lab(x(nl/2)+17,10,[2023],sz:7.5pt,c:muted)
    lab(x((n+nl)/2),10,[2024],sz:7.5pt,c:muted)
  }
  for (j,row) in sample.enumerate(){
    assert(int(row.at(2))==j+1)
    for (r,i) in order.enumerate(){
      let v=row.at(t.first().position(u=>u==tags.at(i)))
      let k=if v=="" {0} else {int(v)}
      panelrect(x(j)+0.08,y(r)+0.14,dx - 0.16,dy - 0.28,ltones.at(k))
    }
    if row.at(6)!="" and row.at(7)==""{
      at(x(j),y(0),rect(width:dx*1mm,height:dy*2mm,stroke:0.64pt+rust,fill:none))
    }
  }
  stroke(x(nl),12.5,x(nl),46.2,pen:0.52pt+ink)
  for k in (if q== -50 {(1,10,20,30,40,50)}else{(1,5,10,15,17)}){
    lab(x(k - 0.5),49.2,str(k),sz:6.9pt,c:muted)
  }
}
#lab(2,49.2,[事件序号],sz:7.0pt,c:muted,side:left)
