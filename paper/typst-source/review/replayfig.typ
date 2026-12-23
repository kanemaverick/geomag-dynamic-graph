#import "design.typ": *
#let stroke-path=curve
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:98)
#let rep=csv("plots/p5_rep.csv").slice(1).filter(r=>r.at(5)=="pre" and r.at(7)=="0.7" and r.at(8)=="night_minus_day")
#let test=csv("plots/replay_case_effects.csv").slice(1).last()
#let ann=csv("plots/replay_annual.csv").slice(1)
#assert(rep.len()==13 and test.first()=="night_minus_day")
#ptitle("a",0.6,3.4,[事前的夜侧减日侧效应])
#let yr=(1997,1998,1999,2000,2001,2002,2003,2004,2005,2006,2007,2008)
#let x(q)=60.7+11.3*q
#let y(i)=16.6+i*4.53
#lab(1,10,[年份],sz:7pt,c:muted,side:left)
#lab(23.4,10,[配对数],sz:7pt,c:muted,side:right)
#lab(53,10,[百分点与日簇 95% 区间],sz:7.15pt,c:muted)
#for i in (12,13){panelrect(0.9,y(i)+0.7,79.4,4.43,fog)}
#for k in (-3,-2,-1,0,1){
 stroke(x(k),13.4,x(k),81.8,pen:if k==0{dash(ink,width:0.62pt)}else{0.37pt+pale})
 lab(x(k),85.4,fix(k,0,signed:true),sz:7.25pt,c:muted)
}
#for (i,t) in (yr+(0,1)).enumerate(){
 let agg=i>=12
 let row=if t==2005{test}else if agg{rep.filter(r=>r.at(1)=="all").at(t)}else{rep.find(r=>r.at(1)==str(t))}
 let j=if t==2005{4}else{10}
 let n=row.at(if t==2005{1}else{2})
 let (v,l,h)=row.slice(j,j+3).map(float)
 let p=if agg{y(i)+3}else{y(i)}
 let col=if t==2005{rust}else if (t>=2006 or t==1){teal}else{blue}
 lab(1.2,p,if agg{("97–04","06–08").at(t)}else{str(t)},sz:7.14pt,c:col,side:left,b:if agg{"bold"}else{"regular"})
 lab(23,p,n,sz:7.05pt,c:muted,side:right)
 stroke(x(l),p,x(h),p,pen:if agg{1.14pt+col}else{0.75pt+col.lighten(12%)})
 if agg{sq(x(v),p,r:1.02,col:col,outline:0.37pt+white)}else{dot(x(v),p,r:0.91,col:col,outline:0.33pt+white)}
}
#lab(40.5,93.5,[相对基线的变化差（百分点）],sz:7.48pt,c:muted)
#ptitle("b",85.2,3.4,[2005 年全年逐时刻预警])
#let xx(t)=95.7+19.1*calc.log(t/0.0005,base:10)
#let yy(t)=73.1-515*t
#let prev=1627/76121
#for k in (0.001,0.01,0.1,1.0){
 stroke(xx(k),yy(0),xx(k),yy(0.1),pen:0.37pt+pale)
 lab(xx(k),77.4,str(k*100).replace(".0",""),c:muted,sz:7.15pt)
}
#for k in (0,2,4,6,8,10){
 stroke(xx(0.0005),yy(k/100),xx(1),yy(k/100),pen:if k==0{0.59pt+muted}else{0.38pt+pale})
 lab(xx(0.0005)-1.8,yy(k/100),str(k),side:right,c:muted,sz:7.15pt)
}
#lab(88.5,15.3,[查准率（%）],sz:7.55pt,c:muted,side:left)
#lab(126.5,84.4,[查全率（%，对数坐标）],sz:7.45pt,c:muted)
#for (j,mark) in ("S","activity").enumerate(){
 let col=if j==0{blue}else{rust}
 let raw=csv("plots/replay_pr_"+mark+".csv").slice(1)
 let points=raw.filter(r=>int(r.at(1))>0)
 let xs=points.map(r=>float(r.at(4)))
 let ys=points.map(r=>float(r.at(5)))
 let ap=points.map(r=>int(r.at(1))*float(r.at(5))).sum()/1627
 assert(calc.abs(ap - float(ann.find(r=>r.first()==mark+"_ap").at(1))) < 1e-10)
 let pen=0.82pt+col
 let coords=()
 for (i,q) in xs.enumerate(){
   if i>0{coords.push((xx(xs.at(i - 1))*u,yy(ys.at(i))*u))}
   coords.push((xx(q)*u,yy(ys.at(i))*u))
 }
 at(0,0,stroke-path(stroke-path.move(coords.first()),..coords.slice(1).map(stroke-path.line),stroke:pen,fill:none))
 let topx=87.4+j*38.8
 stroke(topx,10,topx+4.2,10,pen:1.05pt+col)
 let tag=if j==0{[分区差]}else{[活动度]}
 lab(topx+5.3,10,[#tag　AP #fix(ap*100,2)%],side:left,c:col,sz:7.1pt)
}
#stroke(xx(0.0005),yy(prev),xx(1),yy(prev),pen:dash(muted,width:0.74pt))
#lab(126.5,93.5,[虚线为可评估时刻的阳性率 2.14%],sz:7.2pt,c:muted)
