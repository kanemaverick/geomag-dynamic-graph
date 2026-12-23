#import "design.typ": *
#import "plotstyle.typ": *
#import "xmetrics.typ": dst,ae
#show: b=>chartbase(b,h:65)
#let comps=(4,6,5,3)
#let y(i)=18+i*8.7
#for (i,j) in comps.enumerate(){
 if i==0{panelrect(0.5,y(i)-4,165,8,rgb("#eef5f4"))}
 lab(1.4,y(i),dst.labels.at(j),sz:8.3pt,side:left,b:if i==0{"bold"}else{"regular"},c:if i==0{teal}else{ink})
}
#for (s,z) in (dst,ae).enumerate(){
 let anchor=28.0+s*70.2
 let T=if s==0{(-0.04,-0.02,0.0,0.02)}else{(-1.5,-1.0,-0.5,0.0,0.5)}
 let limits=if s==0{(-0.045,0.024)}else{(-1.64,0.61)}
 let x(q)=anchor+49*(q - limits.first())/(limits.last()-limits.first())
 ptitle(if s==0{"a"}else{"b"},anchor - 1.2,4.5,if s==0{[Dst　平均 RMSE 差（nT）]}else{[AE　平均 RMSE 差（nT）]})
 for q in T{
  stroke(x(q),11,x(q),49,pen:if q==0{0.76pt+muted}else{0.36pt+pale})
  lab(x(q),52.5,if q==0{"0"}else{fix(q,if s==0{2}else{1})},sz:7.45pt,c:muted)
 }
 stroke(x(limits.first()),49,x(limits.last()),49,pen:0.44pt+hair)
 for (i,j) in comps.enumerate(){
  let (val,lo,hi)=(z.diff)(j)
  assert(lo>=limits.first() and hi<=limits.last())
  let c=if i==0{teal}else{blue}
  stroke(x(lo),y(i),x(hi),y(i),pen:1.05pt+c)
  for v in (lo,hi) {stroke(x(v),y(i)-1.1,x(v),y(i)+1.1,pen:0.82pt+c)}
  dot(x(val),y(i),r:1.27,col:c,outline:0.55pt+white)
  lab(anchor+66.3,y(i),fix(val,3,signed:true),sz:7.9pt,c:c,b:"medium",side:right)
 }
}
#stroke(0.7,9.1,165.3,9.1,pen:0.42pt+hair)
#lab(1.4,4.5,[对照],sz:8.5pt,side:left,b:"bold")
#lab(83,61,[实测动态图减各行对照　　负值表示动态图误差较小　　横线为 95% 配对区间],sz:8.05pt,c:muted)
