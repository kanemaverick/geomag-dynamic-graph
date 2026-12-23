#import "design.typ": *
#import "plotstyle.typ": *
#show: b=>chartbase(b,h:49)
#let a=csv("plots/state_contrasts.csv").slice(1).filter(r=>r.first()=="ae")
#let keys=("A","B","C","all")
#let item(k,c)=a.find(r=>r.at(1)==k and r.at(8)==c)
#let cs=("gnn_identity","gnn_static_qd","gnn_dynamic_perm")
#let x(v)=56+(v+3.3)*4.98
#let y(i)=12.1+8.15*i
#let pos=(126.2,145.5,164.1)
#let colors=(teal,blue,rust)
#let indicate(x1,y1,i,c)={
 if i==0{dot(x1,y1,r:0.9,col:c,outline:0.32pt+white)}
 else if i==1{sq(x1,y1,r:0.8,col:c,outline:0.32pt+white)}
 else{at(x1 - 0.84,y1 - 0.84,polygon((0.84mm,0pt),(1.68mm,0.84mm),(0.84mm,1.68mm),(0pt,0.84mm),fill:c,stroke:0.23pt+white))}
}
#panelrect(0,y(2)-4.0,166,8.0,rgb("#fbf1eb"))
#stroke(0.3,7.3,165.7,7.3,pen:0.4pt+hair)
#stroke(0.3,y(3)-4.0,165.7,y(3)-4.0,pen:0.4pt+hair)
#lab(0.8,3.1,[发布时段分组],b:"bold",side:left)
#lab(50.1,3.1,[起点数],b:"bold",side:right)
#lab(84.3,3.1,[动态图减对照的平均 RMSE（nT）],sz:7.7pt,b:"bold")
#for q in (-3,-1,0,2,4,6,8){
 stroke(x(q),7.5,x(q),41.3,pen:if q==0{0.8pt+muted}else{0.39pt+pale})
 lab(x(q),45,sgn(q),sz:7.55pt,c:muted)
}
#for (j,c) in cs.enumerate(){
 let clr=colors.at(j)
 let tx=pos.at(j)
 let t=("单位","静态","置换").at(j)
 indicate(tx - 9.4,3.1,j,clr)
 lab(tx,3.1,t,side:right,b:"bold",c:clr,sz:8pt)
 for (i,k) in keys.enumerate(){
   let r=item(k,c)
   let (d,lo,hi)=r.slice(12,15).map(float)
   if j==0{
     lab(0.8,y(i),("过去一天已越线","合格，随后未首穿","合格，即将首穿","全期").at(i),side:left,sz:8.15pt,b:if i==2{"bold"}else{"regular"})
     lab(50.1,y(i),("7,448","18,260","534","26,242").at(i),side:right,sz:8.25pt)
     assert(int(r.at(2))==(7448,18260,534,26242).at(i))
   }
   let yy=y(i)+(j - 1)*2.18
   stroke(x(lo),yy,x(hi),yy,pen:0.95pt+clr)
   indicate(x(d),yy,j,clr)
   lab(tx,y(i),fix(d,2,signed:true),sz:8.2pt,side:right,b:if i==2{"bold"}else{"medium"},c:clr)
 }
}
#stroke(x(-3.3),41.3,x(8.1),41.3,pen:0.45pt+hair)
