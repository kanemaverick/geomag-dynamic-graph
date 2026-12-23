#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:137)
#let records=csv("plots/coverage.csv").slice(1,69)
#assert(records.len()==68)
#let pal=(rgb("#dfe5e8"),rgb("#d9a982"),rgb("#f0d9af"),rgb("#82b8ae"),rgb("#1d6d71"))
#let shade(q)=if q==0 {pal.at(0)} else if q < 0.5 {pal.at(1)} else if q < 0.9 {pal.at(2)} else if q < 0.99 {pal.at(3)} else {pal.at(4)}
#for k in range(2) {
  let x0=10.7+84*k
  let x(j)=x0+j*4.9+if j >= 11 {2.2} else if j >= 10 {1.1} else {0}
  let y(i)=13.99+3.2*i
  lab(x0 - 1.0,9.6,[台站],sz:7.3pt,b:"bold",side:right)
  for (j,v) in ((0,[训练]),(10,[验]),(11,[测试])) {
    let j1=if j==0 {9} else if j==10 {10} else {12}
    let c=if j==0 {blue} else if j==10 {muted} else {rust}
    lab((x(j)+x(j1)+4.55)/2,2.3,v,sz:7.2pt,c:c,b:"bold")
    stroke(x(j),5.5,x(j1)+4.55,5.5,pen:0.72pt+c)
  }
  for j in range(13) {lab(x(j)+2.21,9.65,str(12+j),sz:6.8pt,c:muted)}
  for (i,row) in records.slice(k*34,k*34+34).enumerate(){
    lab(x0 - 1.1,y(i)+1.37,row.first(),sz:7.00pt,c:if row.first()=="MOS" {rust} else {ink},side:right)
    for j in range(13) {
      let p=float(row.at(j+1))
      panelrect(x(j),y(i),4.61,2.86,shade(p))
    }
    lab(x(12)+6.6,y(i)+1.37,fix(100*float(row.at(16)),0),sz:6.7pt,c:muted,side:left)
  }
  lab(x(12)+6.4,9.6,[%],sz:6.9pt,c:muted,side:left)
}
#for (j,l) in ("无观测","0–50%","50–90%","90–99%","≥99%").enumerate(){
  let x=16.5+j*28.1
  panelrect(x,126,5.1,3.0,pal.at(j))
  lab(x+6.5,127.5,l,sz:7.2pt,c:ink,side:left)
}
#lab(83,134,[年份省略前两位。每组最右侧给出该站 2023—2024 年有效小时占比的整数近似。],sz:7.35pt,c:muted)
