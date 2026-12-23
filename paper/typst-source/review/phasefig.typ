#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:63)
#let counts=csv("plots/phase_raw_counts.csv").slice(1)
#let summary=csv("plots/phase_summary.csv").slice(1)
#assert(counts.len()==1911)
#let y(d)=48 - d * 2.10
#let keys=("event","quiet","at_risk")
#let x0(j)=11.4+j*53.25
#let vals(g,window)={
 let rs=counts.filter(r=>r.at(3)==g and r.at(6)==window)
 assert(rs.len()==if window=="near"{147}else{490})
 let arr=range(12).map(k=>100*rs.map(r=>float(r.at(16+k))/float(r.at(15))).sum()/rs.len())
 let q=if window=="near"{4}else{3}
 let expected(key)=100*float(summary.find(r=>r.first()==g and r.at(1)==key).at(q))
 assert(calc.abs(arr.first() - expected("D0")) < 1e-6)
 assert(calc.abs(arr.sum()/12 - expected("E")) < 1e-6)
 arr
}
#for (j,g) in keys.enumerate(){
  let x(k)=x0(j)+(k+5)*3.96
  ptitle(("a","b","c").at(j),x0(j)-2,4.4,("越线事件","平静对照","风险对照").at(j))
  panelrect(x(0)-1.94,y(16),3.88,33.6,fog)
  for q in (0,4,8,12,16){
    stroke(x(-5)-1.6,y(q),x(6)+1.6,y(q),pen:if q==0{0.5pt+hair}else{0.38pt+pale})
    if j==0{lab(x(-5)-3,y(q),str(q)+"%",sz:7.15pt,c:muted,side:right)}
  }
  for k in (-5,-3,0,3,6){lab(x(k),51.6,sgn(k),sz:7.4pt,c:muted)}
  for (s,v) in ("far","near").enumerate(){
    let a=vals(g,v)
    let c=if s==0{blue}else{rust}
    for k in range(-5,7){
      let xp=x(k)+if s==0{-0.72}else{0.72}
      let d=a.at(k)
      stroke(xp,48,xp,y(d),pen:0.92pt+c)
      if s==0{dot(xp,y(d),r:0.68,col:c)}else{sq(xp,y(d),r:0.6,col:c)}
      if k==0{
        let pos=if s==0{-1.7}else{1.7}
        lab(xp+pos,y(d),fix(d,2),sz:7.8pt,b:"bold",side:if s==0{right}else{left},c:c)
      }
    }
  }
}
#dot(44,4.4,r:0.94,col:blue)
#lab(41.3,4.4,[远窗],sz:7.9pt,c:blue,side:right)
#sq(57.5,4.4,r:0.86,col:rust)
#lab(54.8,4.4,[近窗],sz:7.9pt,c:rust,side:right)
#lab(83,59,[相对移位格数（每格 1 小时）　　纵轴为达标站对百分比　　灰带为原始对时],c:muted,sz:8.1pt)
