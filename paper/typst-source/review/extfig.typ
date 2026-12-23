#import "design.typ": *
#import "plotstyle.typ": *
#import "metrics.typ": names,tags
#show: body=>chartbase(body,h:75)
#let rows=csv("plots/ext_bootstrap.csv").slice(1).filter(r=>r.at(5)=="mean3")
#let a=rows.filter(r=>r.first()=="mask_minus_full")
#let b=rows.filter(r=>r.first()=="primary")
#let c=rows.filter(r=>r.first()=="mechanism")
#assert(a.len()==11 and b.len()==3 and c.len()==3)
#let ids=tags+("gnn_absolute","gnn_signed")
#let m=names+("绝对值图","带符号图")
#let x(l)=25.2+235*l
#let v(l)=136.3+346*l
#let mark(f,y,r,tone,numx,shape:false)={
 let (p,lo,hi)=r.slice(8,11).map(float)
 assert(lo <= p and p <= hi)
 stroke(f(lo),y,f(hi),y,pen:1.1pt+tone)
 for i in (lo,hi){stroke(f(i),y - 0.87,f(i),y+0.87,pen:0.5pt+tone)}
 if shape {sq(f(p),y,r:1.05,col:tone,outline:0.4pt+white)}else{dot(f(p),y,r:1.15,col:tone,outline:0.4pt+white)}
 lab(numx,y,fix(p,3,signed:true),side:right,sz:7.6pt,c:tone,b:"medium")
}
#ptitle("a",1,3.7,[屏蔽 53 站对预报误差的影响])
#ptitle("b",84.5,3.7,[相同覆盖条件下改变边的定义])
#for k in (0,0.05,0.10,0.15){
 stroke(x(k),13.5,x(k),60.8,pen:if k==0{0.56pt+muted}else{0.35pt+pale})
 lab(x(k),64.6,if k==0{"0"}else{fix(k,2)},sz:7pt,c:muted)
}
#for (i,k) in range(4,11).enumerate(){
 let y=17.5+6.65*i
 let tone=if k==8 {rust}else{blue}
 let t=if k==4 {[无图 GRU]}else{m.at(k)}
 lab(1.5,y,t,side:left,sz:7.55pt,c:if k==8{rust}else{ink})
 mark(x,y,a.find(r=>r.at(2)==ids.at(k)),tone,80.4)
}
#for i in range(2){
 let xx=91.5+31.9*i
 let col=if i==0{teal}else{blue}
 let tx=if i==0{[实测减单位图]}else{[带符号减绝对值图]}
 if i==0{dot(xx,10,r:1.05,col:col)}else{sq(xx,10,r:0.93,col:col)}
 lab(xx+2.5,10,tx,c:col,sz:7.25pt,side:left)
}
#for k in (-0.06,-0.03,0,0.03){
 stroke(v(k),14.5,v(k),60.8,pen:if k==0{0.63pt+muted}else{0.35pt+pale})
 lab(v(k),64.6,if k==0{"0"}else{fix(k,2,signed:true)},sz:7pt,c:muted)
}
#for (i,key) in ("full_2324","masked_2324","year_2025").enumerate(){
 let y=21.1+i*15.8
 lab(85.3,y - 1.9,("2023–24","2023–24","2025").at(i),side:left,sz:7.37pt,c:ink)
 lab(85.3,y+2.3,("原网","仅留 15 站","15 站").at(i),side:left,sz:7.1pt,c:muted)
 if i < 2{stroke(85.3,y+7.9,164.6,y+7.9,pen:0.4pt+pale)}
 mark(v,y - 2.85,b.find(r=>r.at(1)==key),teal,164.5)
 mark(v,y+2.85,c.find(r=>r.at(1)==key),blue,164.5,shape:true)
}
#lab(42,71.3,[同一时刻屏蔽后的平均 RMSE 增量 (nT)],sz:7.25pt,c:muted)
#lab(124.7,71.3,[两模型的平均 RMSE 差值 (nT)],sz:7.25pt,c:muted)
