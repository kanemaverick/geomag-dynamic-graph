#import "design.typ": *
#import "plotstyle.typ": *
#show: body=>chartbase(body,h:39.6)
#let arrow(x,y,end,c:muted)={
  stroke(x,y,end - 0.54,y,pen:0.62pt+c)
  at(end - 1.9,y - 0.86,polygon((0mm,0mm),(1.9mm,0.86mm),(0mm,1.72mm),fill:c))
}
#let mark(x,y,title,subtitle,w,c:teal,bg:white)={
  at(x - w/2,y - 5.27,rect(width:w*u,height:10.54mm,stroke:0.58pt+c,fill:bg))
  lab(x,y - 1.74,title,sz:8.24pt,c:c,b:"bold")
  lab(x,y+2.28,subtitle,sz:7.25pt,c:ink)
}
#let ytop=7.55
#let ylow=23.35
#mark(14.8,ytop,[多站历史],[68 站 × 12 h × 12],28.5)
#mark(46.6,ytop,[共享 GRU],[每站 48 维],23)
#mark(79.1,ytop,[两层消息传递],[替换邻接矩阵],29.5,c:rust,bg:rgb("#fcf1eb"))
#mark(112.25,ytop,[全站读出],[注意力 / 最大值 / σ],28.3)
#arrow(29.2,ytop,34.8)
#arrow(58.3,ytop,64.15)
#arrow(94.0,ytop,97.9)
#mark(14.8,ylow,[全局历史],[12 h × 14],28.5,c:blue)
#mark(46.6,ylow,[全局 GRU],[32 维],23,c:blue)
#arrow(29.2,ylow,34.8)
#mark(147.9,15.45,[融合与回归],[三个时效的增量],34,c:ink,bg:fog)
#stroke(126.45,ytop,128.4,ytop,pen:0.6pt+muted)
#stroke(128.4,ytop,128.4,13.28,pen:0.6pt+muted)
#arrow(128.4,13.28,130.9)
#stroke(58.3,ylow,128.4,ylow,pen:0.6pt+muted)
#stroke(128.4,ylow,128.4,17.75,pen:0.6pt+muted)
#arrow(128.4,17.75,130.9)
#stroke(14.8,28.7,14.8,34.5,pen:0.6pt+muted)
#arrow(14.8,34.5,129.7)
#panelrect(34,30.75,68,7.5,white)
#lab(68,34.51,[当前 Dst 与历史 Dst 差的线性预测],sz:8.25pt,c:blue)
#stroke(147.9,20.76,147.9,27.4,pen:0.62pt+muted)
#at(147.03,26.9,polygon((0mm,0mm),(1.74mm,0mm),(0.87mm,1.89mm),fill:muted))
#panelrect(129.8,29.14,35.1,9.5,teal)
#lab(147.35,33.93,[Dst　1 / 2 / 3 h],sz:9.0pt,c:white,b:"bold")
