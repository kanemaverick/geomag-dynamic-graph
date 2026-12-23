#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:103)
#let st=csv("plots/snapshot_nodes.csv").slice(1).filter(r=>r.first()=="S2" and r.at(6)=="True").sorted(key:r=>calc.abs(float(r.at(10)))).rev().map(r=>r.at(5))
#let pp=csv("plots/s2_signed.csv").slice(1)
#assert(st.len()==43 and pp.len()==903 and st.at(6)=="LRV" and pp.all(r=>r.at(2)=="12"))
#let palette=(rgb("#8e2a1a"),rgb("#dc6934"),rgb("#f7caab"),rgb("#efefed"),rgb("#add3e5"),rgb("#3f86ab"),rgb("#083e62"))
#let color(r)={
 let q=calc.abs(r)
 let h=if q>=0.9{3}else if q>=0.7{2}else if q>=0.4{1}else{0}
 palette.at(if r>=0{3+h}else{3 - h})
}
#let size=1.47
#let wh=43*size
#let topy=16.4
#for i in range(2){
 let xx=13.9+83.9*i
 ptitle(if i==0{"a"}else{"b"},0.9+83.9*i,3.4,if i==0{[完整 12 小时窗]}else{[去掉最后一个小时增量]})
 let pt(k)=xx+k*size
 let ht(k)=topy+k*size
 for n in range(43){panelrect(pt(n),ht(n),size+0.02,size+0.02,rgb("#c6ccce"))}
 for r in pp{
   let a=st.position(s=>s==r.at(0))
   let b=st.position(s=>s==r.at(1))
   let c=color(float(r.at(3+i)))
   panelrect(pt(a),ht(b),size+0.02,size+0.02,c)
   panelrect(pt(b),ht(a),size+0.02,size+0.02,c)
 }
 for g in (9,23){
   stroke(pt(g),ht(0),pt(g),ht(43),pen:0.65pt+white)
   stroke(pt(0),ht(g),pt(43),ht(g),pen:0.65pt+white)
 }
 for (a,b,txt) in ((0,9,[高纬]),(9,23,[中纬]),(23,43,[低纬])){
   let mid=(a+b)/2
   lab(pt(mid),11.4,txt,sz:7.5pt,c:muted)
   stroke(pt(a)+0.4,14.4,pt(b)-0.4,14.4,pen:0.62pt+muted)
   stroke(xx - 1.6,ht(a)+0.3,xx - 1.6,ht(b)-0.3,pen:0.62pt+muted)
   lab(xx - 7.4,if a==0{ht(2.35)}else{ht(mid)},txt,sz:7.05pt,c:muted)
 }
 let yy=ht(6.5)
 lab(xx - 6.8,yy,[LRV],sz:6.8pt,b:"bold",c:ink)
 stroke(xx - 3.7,yy,xx+0.1,yy,pen:0.83pt+ink)
 stroke(pt(23),ht(6),pt(43),ht(6),pen:0.58pt+ink)
 stroke(pt(23),ht(7),pt(43),ht(7),pen:0.58pt+ink)
 for n in (23,43){stroke(pt(n),ht(6),pt(n),ht(7),pen:0.58pt+ink)}
 lab(xx+wh/2,84.1,if i==0{[417 条强正边　·　244 条强负边]}else{[111 条强正边　·　8 条强负边]},c:ink,b:"medium",sz:7.55pt)
}
#let stops=(0,5.6,16.8,33.6,78.4,95.2,106.4,112.0)
#for j in range(7){panelrect(28+stops.at(j),90,stops.at(j+1)-stops.at(j)+0.01,3.8,palette.at(j))}
#for (j,a) in (-1,-0.9,-0.7,-0.4,0.4,0.7,0.9,1).enumerate(){lab(28+stops.at(j),97.5,if calc.abs(a)==1{fix(a,0)}else{fix(a,1)},sz:6.7pt,c:muted)}
#lab(21.4,91.8,[相关系数],sz:7.25pt,c:muted,side:right)
#lab(145,91.8,[对角线留灰],sz:6.98pt,c:muted,side:left)
