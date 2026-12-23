#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:63.6)
#let c=csv("plots/op_curve.csv").slice(1)
#let m=csv("plots/op_metrics.csv").slice(1)
#let y(a)=48.6 - 35.6*a
#let styles=(("persistence","持续性",rgb("#788895"),0.78pt),("gnn_identity","单位图",warm,0.95pt),("gnn_dynamic_obs","实测动态图",teal,0.82pt))
#for (i,sc) in ("S23","S123").enumerate(){
  let x(a)=11.4+i*83.1+66.7*a
  ptitle(("a","b").at(i),0.7+i*83.1,3.4,([首穿在第 2 或第 3 小时],[首穿在第 1 至第 3 小时]).at(i))
  lab(x(0)-6.7,9.2,[查准率（%）],side:left,c:muted,sz:7.2pt)
  lab(x(1),9.2,("99 个阳性时刻","149 个阳性时刻").at(i),side:right,c:muted,sz:7.2pt)
  for t in range(0,101,step:25){
    stroke(x(0),y(t/100),x(1),y(t/100),pen:if t==0{0.62pt+muted}else{0.43pt+pale})
    stroke(x(t/100),y(0),x(t/100),y(1),pen:if t==0{0.62pt+muted}else{0.43pt+pale})
    lab(x(0)-1.5,y(t/100),str(t),sz:7pt,c:muted,side:right)
    lab(x(t/100),52.2,str(t),sz:7pt,c:muted)
  }
  for (id,name,tint,w) in styles{
    let a=c.filter(r=>r.first()==sc and r.at(1)==id)
    let last=0
    let pp=1
    let ap=0
    for r in a.slice(1) {
      let rr=float(r.at(3))
      let p=float(r.at(4))
      assert(rr >= last and p >= 0 and p <= 1)
      ap+=(rr - last)*p
      if last > 0 { stroke(x(last),y(pp),x(last),y(p),pen:w+tint) }
      if rr > last { stroke(x(last),y(p),x(rr),y(p),pen:w+tint) }
      last=rr
      pp=p
    }
    let ref=m.find(r=>r.first()==sc and r.at(1)==id)
    assert(last==1 and calc.abs(float(ref.at(6)) - ap) < 1e-10)
  }
}
#for (j,(id,name,tint,w)) in styles.enumerate(){
 let p=(9.0,39.5,69.5).at(j)
 stroke(p,59.3,p+7,59.3,pen:1.45pt+tint)
 lab(p+9,59.3,name,c:ink,side:left,sz:7.85pt)
}
#lab(161.4,59.3,[两图横轴均为查全率（%）],side:right,sz:7.8pt,c:muted)
