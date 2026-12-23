#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:99)
#let data=csv("plots/p5_curves.csv").slice(1).filter(r=>r.at(1)=="all" and r.at(5)=="0.7")
#let sec=csv("plots/p5_sector.csv").slice(1).filter(r=>r.at(1)=="dN" and r.at(2)=="0.7")
#assert(sec.len()==4)
#let pan(x0,tl,n,lo,sets)={
 ptitle(n,x0+0.8,3.05,tl)
 let xx(t)=x0+9.9+(t+60)*0.488
 let yy(z)=51.5 - (z - lo)*4.1
 for z in range(lo,lo+10,step:3){
  lab(x0+7.5,yy(z),fix(z,0,signed:true),side:right,c:muted,sz:7pt)
  stroke(xx(-60),yy(z),xx(80),yy(z),pen:if z==0{0.55pt+muted}else{0.34pt+pale})
 }
 for t in (-60,-40,-20,0,20,40,60,80){
  lab(xx(t),55.4,fix(t,0),sz:6.9pt,c:muted)
  stroke(xx(t),51.7,xx(t),52.8,pen:0.38pt+hair)
 }
 for t in (-55,-35,-15,-5,70,80){
   stroke(xx(t),14.6,xx(t),51.5,pen:dash(pale,width:0.36pt))
 }
 stroke(xx(0),14.3,xx(0),51.5,pen:dash(muted,width:0.56pt))
 for (i,s) in sets.enumerate(){
  let (reg,sig,col,txt)=s
  let d=data.filter(r=>r.at(0)==reg and r.at(4)==sig)
  assert(d.len()==29 and d.first().at(6)=="-60" and d.last().at(6)=="80")
  let xs=d.map(r=>xx(int(r.at(6))))
  let py(k)=d.map(r=>yy(100*float(r.at(k))))
  band(xs,py(17),py(18),col.transparentize(83%))
  curve(xs,py(16),if i==0{1.07pt+col}else{dash(col,width:1.02pt)})
  let p=x0+10+i*35.5
  stroke(p,10,p+5.5,10,pen:if i==0{1.07pt+col}else{dash(col,width:1.02pt)})
  lab(p+7.1,10,txt,sz:7.25pt,c:col,side:left)
 }
 lab(x0+44.1,61.2,[距目录扩展起点 (min)],sz:7.15pt,c:muted)
}
#pan(0,[全网的变化差（百分点）],"a",-3,(("all","dN",blue,[ΔN　2,035 对]),("all","N",rust,[N　2,035 对])))
#pan(84.2,[区内 ΔN 变化差（百分点）],"b",-6,(("night","dN",teal,[夜侧　1,680 对]),("day","dN",rust,[日侧　1,579 对])))
#ptitle("c",0.8,69.3,[双区均合格的 1,224 对事件])
#lab(6,76.7,[夜侧减日侧，ΔN],sz:8pt,c:teal,side:left,b:"bold")
#lab(6,83.2,[变化差与 95% 区间],sz:7.5pt,c:muted,side:left)
#lab(6,89.6,[单位为百分点],sz:7.5pt,c:muted,side:left)
#let linepos(p)=84+(p+6)*9.1
#for k in (-6,-5,-4,-3,-2,-1,0){
 stroke(linepos(k),67,linepos(k),93,pen:if k==0{0.62pt+muted}else{0.35pt+pale})
 lab(linepos(k),96,fix(k,0),sz:7pt,c:muted)
}
#for (i,row) in sec.enumerate(){
 let y=70+i*6.7
 let tt=("−15 至 −5 min","+5 至 +15 min","+20 至 +35 min","+70 至 +80 min").at(i)
 let (m,lo,hi)=row.slice(7,10).map(x=>float(x)*100)
 lab(78,y,tt,sz:7.45pt,c:ink,side:right)
 stroke(linepos(lo),y,linepos(hi),y,pen:1.15pt+teal)
 dot(linepos(m),y,r:1.18,col:teal,outline:0.38pt+white)
 lab(160.9,y,fix(m,2,signed:true),sz:7.8pt,side:right,b:"bold",c:teal)
}
