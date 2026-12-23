#import "design.typ": *
#import "plotstyle.typ": *
#show: d=>chartbase(d,h:85)
#let fac=csv("plots/s2_factors.csv").slice(1)
#let obs=csv("plots/s2_signed.csv").slice(1)
#let st=csv("plots/snapshot_nodes.csv").slice(1).filter(r=>r.first()=="S2" and r.at(6)=="True")
#let mv=(:)
#for f in fac{mv.insert(f.first(),(float(f.at(4)),float(f.at(5))))}
#let pairs=obs.map(p=>{
 let (a,b)=mv.at(p.first())
 let (c,d)=mv.at(p.at(1))
 let h=float(p.at(3))
 let k=float(p.at(4))
 let q=b*d
 let t=(h>=0.7 and k < 0.7) or (h <= -0.7 and k> -0.7)
 assert(calc.abs(h - (a*c*k+q)) < 1e-12)
 (q,h,if not t{0}else if calc.abs(q)>=0.7 and q*h>0{1}else{2})
})
#assert(pairs.len()==903 and st.len()==43)
#assert(pairs.filter(p=>p.last()==1).len()==572 and pairs.filter(p=>p.last()==2).len()==8)
#ptitle("a",0.6,3.8,[末小时在各站的归一化贡献])
#ptitle("b",84,3.8,[边的更新与站对乘积])
#let yy(y)=41.4 - y*26
#let x1(x)=10.2+0.7333*x
#let x2(x)=128.4+31.6*x
#for k in (1,2){
 let le=if k==1{x1(0)}else{x2(-1)}
 let ri=if k==1{x1(90)}else{x2(1)}
 if k==1{
  panelrect(x1(60),yy(1),x1(90) - x1(60),52,rgb("#f7eee8"))
  panelrect(x1(0),yy(1),x1(40) - x1(0),52,rgb("#eef5f7"))
 }else{
  for v in (-0.7,0.7){
    stroke(le,yy(v),ri,yy(v),pen:dash(rust,width:0.53pt))
    stroke(x2(v),yy(-1),x2(v),yy(1),pen:dash(rust,width:0.53pt))
  }
  stroke(le,yy(-1),ri,yy(1),pen:0.63pt+muted)
 }
 for v in (-1,-0.5,0,0.5,1){
  stroke(le,yy(v),ri,yy(v),pen:if v==0{0.54pt+hair}else{0.34pt+pale})
  lab(le - 1.9,yy(v),sgn(v),sz:7.25pt,c:muted,side:right)
 }
 stroke(le,yy(1),le,yy(-1),pen:0.53pt+muted)
 stroke(le,yy(-1),ri,yy(-1),pen:0.53pt+muted)
}
#lab(10,11,[$b_i$],sz:8.8pt,side:left)
#lab(96.6,11,[$r_(i j)$],sz:8.8pt,side:left)
#for v in (0,20,40,60,80,90){
  stroke(x1(v),yy(-1),x1(v),69,pen:0.52pt+muted)
  lab(x1(v),72,str(v)+"°",sz:7.15pt,c:muted)
}
#for v in (-1,-0.7,0,0.7,1){
 stroke(x2(v),yy(-1),x2(v),69,pen:0.52pt+muted)
 lab(x2(v),72,sgn(v),sz:7.12pt,c:muted)
}
#lab(43.2,80.2,[绝对磁纬],sz:8.1pt)
#lab(128.4,80.2,[末小时贡献 $b_i b_j$],sz:8.1pt)
#for s in st{
 let key=s.at(5)
 let lat=calc.abs(float(s.at(10)))
 let val=mv.at(key).last()
 let col=if lat>=60{rust}else if lat>=40{teal}else{blue}
 dot(x1(lat),yy(val),r:1.1,col:col,outline:0.28pt+white)
 if key in ("LRV","GDH","FCC","BSL"){
   let (dx,dy)=if key=="LRV"{(4,5.4)}else if key=="GDH"{(-8,-3.6)}else if key=="BSL"{(-6.4,-3.5)}else{(-6.3,-3.7)}
   stroke(x1(lat),yy(val),x1(lat)+dx*0.68,yy(val)+dy*0.68,pen:0.51pt+col)
   lab(x1(lat)+dx,yy(val)+dy,key,sz:7.25pt,c:col,b:"bold")
 }
}
#for k in (0,1,2){
 let tone=(rgb("#98acb599"),rgb("#006e70ba"),rust).at(k)
 for p in pairs.filter(p=>p.last()==k){
   if k==2 {sq(x2(p.at(0)),yy(p.at(1)),r:0.93,col:tone,outline:0.28pt+white)}
   else{dot(x2(p.at(0)),yy(p.at(1)),r:if k==0{0.52}else{0.54},col:tone)}
 }
}
#dot(113,11,r:0.83,col:teal)
#lab(115.3,11,[同号达标 572],sz:7.3pt,side:left)
#sq(140.5,11,r:0.8,col:rust)
#lab(142.8,11,[其余新增 8],sz:7.3pt,side:left)

