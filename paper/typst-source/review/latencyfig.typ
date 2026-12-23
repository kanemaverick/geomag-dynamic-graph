#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:46)
#let xpos(t)=98.6 + 17.7*t
#let labelx=1.1
#let time=( [−4 h],[−3 h],[−2 h],[−1 h],[0 h],[+1 h],[+2 h],[+3 h] )
#let y(i)=16.4 + i*7.05
#let cut=xpos(0) + 8.85
#lab(labelx,9.05,[小时结束时刻],side:left,sz:8.2pt,b:"bold")
#lab(xpos(-2.0),2.8,[发布时已结束的小时（末五段）],sz:7.9pt,c:muted)
#lab(xpos(2),2.8,[未来三个目标小时],sz:7.9pt,c:rust)
#stroke(1.0,12.3,161,12.3,pen:0.56pt+hair)
#for i in range(8){
  let t=i - 4
  let x=xpos(t)
  lab(x,9.1,time.at(i),c:if t<=0{muted}else{rust},sz:8.15pt,b:if t==0{"bold"}else{"regular"})
  for j in range(4) {
    let status=if t>0{if j==0{0}else{2}}else if j==0 or j==1 or (j==2 and t<= -1) {1} else {0}
    let c=(fog,if j==0{blue}else{teal},rgb("#f5e5d9")).at(status)
    panelrect(x - 8.06,y(j)-2.66,16.12,5.32,c)
    if status==2 { lab(x,y(j),[Dst],sz:7.6pt,b:"medium",c:rust) }
    if status==0 and t<=0{lab(x,y(j),[—],sz:8pt,c:muted)}
    if t==0 and (j in (0,1)) {lab(x,y(j),[最新],sz:7.35pt,b:"medium",c:white)}
    if t== -1 and j==2 {lab(x,y(j),[最新],sz:7.35pt,b:"medium",c:white)}
  }
}
#for (j,name) in ([台站与太阳风],[常规 Dst],[延迟 Dst],[无历史 Dst]).enumerate(){
 lab(1.0,y(j),name,side:left,sz:7.85pt,b:"medium",c:if j==0{blue}else{ink})
}
#stroke(cut,5.5,cut,41.4,pen:0.9pt+ink)
#lab(cut,43.5,[发报],sz:7.85pt,b:"bold")
#lab(1.0,43.5,[蓝、绿色为可用输入　　灰色为不读入],sz:7.55pt,c:muted,side:left)
