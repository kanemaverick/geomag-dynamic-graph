#import "design.typ": *
#import "plotstyle.typ": *
#import "xmetrics.typ": xm
#import "metrics.typ": nums
#show: body=>chartbase(body,h:54.3)
#let names=([常规],[延迟 1 小时],[无历史])
#let a=xm("latency")
#let b=xm("blind")
#let f=csv("plots/calendar_ci.csv").slice(1).find(v=>v.first()=="full" and v.at(1)=="7" and v.at(10)=="gnn_identity")
#let baseline=f.slice(13,16).map(float)
#let val(k)=float(nums.at(k).at(5))
#let err=((val(3),val(8)),((a.value)(2),(a.value)(7)),((b.value)(2),(b.value)(7)))
#let effects=(baseline,(a.diff)(4),(b.diff)(4))
#assert(calc.abs(baseline.at(0) - val(8) + val(5)) < 0.00001)
#let y(i)=15.2+10.25*i
#ptitle("a",1.6,4.2,[三时效平均 RMSE（nT）])
#ptitle("b",90.5,4.2,[实测动态图减单位图（nT）])
#stroke(1.0,8.5,165.2,8.5,pen:0.58pt+hair)
#let l=calc.floor(calc.min(..err.flatten())/2)*2 - 1
#let r=calc.ceil(calc.max(..err.flatten())/2)*2+1
#let x(a)=24.8+59*(a - l)/(r - l)
#let inc=if r - l > 14{4}else{2}
#for v in range(int(l+1),int(r+1),step:inc){
  stroke(x(v),10,x(v),40,pen:0.44pt+pale)
  lab(x(v),43.6,str(v),sz:7.2pt,c:muted)
}
#stroke(x(l),40,x(r),40,pen:0.56pt+hair)
#assert(effects.flatten().all(n=>n>= -1.05 and n<=0.15))
#let xb(z)=90.7+43.2*(z+1.05)/1.20
#for k in range(-4,1){
  let v=k * 0.25
  stroke(xb(v),10,xb(v),40,pen:if v==0{0.75pt+muted}else{0.45pt+pale})
  lab(xb(v),43.6,if v==0{"0"}else{fix(v,2)},sz:7.1pt,c:muted)
}
#stroke(xb(-1.05),40,xb(0.15),40,pen:0.56pt+hair)
#for i in range(3){
  let yc=y(i)
  lab(1.4,yc,names.at(i),sz:8.05pt,c:ink,b:"medium",side:left)
  let (p,q)=err.at(i)
  stroke(x(p),yc - 1.28,x(q),yc+1.28,pen:0.8pt+hair)
  sq(x(p),yc - 1.28,r:1.12,col:warm)
  dot(x(q),yc+1.28,r:1.3,col:teal)
  let (avg,lo,hi)=effects.at(i)
  stroke(xb(lo),yc,xb(hi),yc,pen:1.18pt+teal)
  for v in (lo,hi){stroke(xb(v),yc - 1.2,xb(v),yc+1.2,pen:0.85pt+teal)}
  dot(xb(avg),yc,r:0.74,col:teal,outline:0.3pt+white)
  lab(150.2,yc - 1.87,fix(avg,4,signed:true),c:teal,sz:8.15pt,b:"bold")
  lab(150.2,yc + 2.0,"["+fix(lo,4,signed:true)+", "+fix(hi,4,signed:true)+"]",c:muted,sz:7.05pt)
}
#sq(3.1,50.0,r:1.08,col:warm)
#lab(6.9,50.0,[不含台站的 MLP],sz:7.8pt,c:muted,side:left)
#dot(45.6,50.0,r:1.2,col:teal)
#lab(49.0,50.0,[实测动态图],sz:7.8pt,c:muted,side:left)
#lab(126.9,50.0,[负值表示动态图误差小　横线为 95% 区间],sz:7.8pt,c:muted)
