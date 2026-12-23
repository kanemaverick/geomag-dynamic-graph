#import "design.typ": *
#set page(width:166mm,height:84.6mm,margin:0mm,fill:white)
#set text(font:sans,size:8.2pt,fill:ink,lang:"zh")
#set par(first-line-indent:0pt,leading:0pt)
#let source = csv("may2024.csv").slice(1)
#let col(k) = source.map(r => float(r.at(k)))
#let x(i) = (19.3 + 140.8 * i / 29) * 1mm
#let row(y, x1, x2, stroke) = place(top+left, dx:x1, dy:y, line(length:x2 - x1, stroke:stroke))
#let lbl(xp,yp,what,sz:8pt,c:ink,b:"regular",side:center) = context {
  let obj = text(size:sz,fill:c,weight:b,what)
  let szbox = measure(obj)
  let offset = if side == right {szbox.width} else if side == center {szbox.width/2} else {0pt}
  place(top+left,dx:xp - offset,dy:yp - szbox.height/2,box(obj))
}
#let panel(a,b,y0,y1,yticks,vec,sym,unit,tone,j) = {
  let pos(v) = (b - (b - a)*(v - y0)/(y1 - y0))*1mm
  for k in yticks {
    let yk=pos(k)
    row(yk,x(0),x(29), (if k==0 {0.45pt+hair} else {0.37pt+pale}))
    lbl(x(0)-1.6mm,yk,str(k).replace("-","−"),sz:7.25pt,c:muted,side:right)
  }
  for i in range(0,30,step:3) {
    place(top+left,dx:x(i),dy:a*1mm,line(end:(0pt,(b - a)*1mm),stroke:(if i==15 {0.66pt+hair} else {0.32pt+pale})))
  }
  for i in (11,18) {
    place(top+left,dx:x(i),dy:a*1mm,line(end:(0pt,(b - a)*1mm),stroke:(paint:if i==11 {rust}else{blue},dash:"dashed",thickness:0.7pt)))
  }
  lbl(0.6mm,a*1mm+1.2mm,[#j],sz:8pt,c:tone,b:"bold",side:left)
  lbl(4.1mm,(a+0.48*(b - a))*1mm,sym,sz:8.55pt,c:ink,b:"bold")
  lbl(4.1mm,(a+0.48*(b - a))*1mm+3.9mm,unit,sz:7.15pt,c:muted)
  for i in range(0,29) {
    place(top+left, dx:x(i),dy:pos(vec.at(i)),line(end:(x(i+1)-x(i),pos(vec.at(i+1))-pos(vec.at(i))),stroke:(paint:tone,thickness:1.24pt,cap:"round")))
  }
  for (i,v) in vec.enumerate() {
    place(top+left,dx:x(i)-0.54mm,dy:pos(v)-0.54mm,circle(radius:0.54mm,fill:tone))
  }
}
#lbl(0.7mm,2.9mm,[2024 年 5 月 · 时段末（UTC）],sz:8.5pt,c:muted,side:left)
#lbl(x(11),2.9mm,[10 日 20 时　首次越线],sz:8.4pt,c:rust,b:"bold")
#lbl(x(18)+1.7mm,2.9mm,[11 日 03 时　谷值],sz:8.4pt,c:blue,b:"bold",side:left)
#panel(8,24,-40,10,(-40,-20,0,10),col(2),[$B_z$],[nT],blue,[a])
#panel(29,45,0,60,(0,20,40,60),col(5),[$P_"dyn"$],[nPa],teal,[b])
#panel(50,76,-430,100,(-400,-300,-200,-100,0,100),col(6),[Dst],[nT],ink,[c])
#let yd(v) = (76-26*(v+430)/530)*1mm
#row(yd(-50),x(0),x(29),(paint:rust,dash:"dotted",thickness:0.75pt))
#lbl(x(27.8),yd(-50)+2.1mm,[−50 nT],c:rust,sz:7.3pt)
#for (idx,val,c) in ((11,-131,rust),(18,-406,blue)) {
  place(top+left,dx:x(idx)-1.1mm,dy:yd(val)-1.1mm,circle(radius:1.1mm,fill:c,stroke:0.6pt+white))
}
#lbl(x(11)-2.6mm,yd(-131)+1.2mm,[−131],c:rust,sz:8.3pt,b:"bold",side:right)
#lbl(x(18)+1.7mm,yd(-406)-2.8mm,[−406],c:blue,sz:8.3pt,b:"bold",side:left)
#for (i,l) in ("10 日 09","12","15","18","21","11 日 00","03","06","09","12").enumerate() {
  lbl(x(i*3),80.4mm,l,sz:7.8pt,c:if i==5 or i==0 {ink} else {muted})
}

