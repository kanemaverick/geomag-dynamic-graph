#import "design.typ": *
#let u = 1mm
#let fog = rgb("#edf2f3")
#let soft = rgb("#dfeeea")
#let cool = rgb("#467797")
#let warm = rgb("#ac4929")
#let sgn(x) = str(x).replace("-", "−")
#let fix(x, digits, signed:false) = {
  let q = calc.round(calc.abs(x)*calc.pow(10,digits))
  let raw = str(int(q))
  let pad = "0"*calc.max(0,digits+1-raw.len()) + raw
  let value = if digits>0 {pad.slice(0,pad.len()-digits)+"."+pad.slice(pad.len()-digits)} else {pad}
  (if x < 0 and q != 0 {"−"} else if signed and q != 0 {"+"} else {""})+value
}
#let at(x,y,object) = place(top+left,dx:x*u,dy:y*u,object)
#let stroke(x,y,x2,y2,pen:0.45pt+hair) = at(x,y,line(end:((x2 - x)*u,(y2 - y)*u),stroke:pen))
#let panelrect(x,y,w,h,c) = at(x,y,rect(width:w*u,height:h*u,fill:c,stroke:none))
#let dash(tone, width:0.65pt) = (paint:tone,thickness:width,dash:"dashed")
#let dot(x,y,r:0.8,col:ink,outline:none) = at(x - r,y - r,circle(radius:r*u,stroke:outline,fill:col))
#let sq(x,y,r:0.8,col:ink,outline:none) = at(x - r,y - r,square(size:2*r*u,stroke:outline,fill:col))
#let lab(x,y,strng,sz:7.9pt,c:ink,b:"regular",side:center) = context {
  let obj=text(font:sans,size:sz,fill:c,weight:b,strng)
  let m = measure(obj)
  let offset=if side==right {m.width} else if side==center {m.width/2} else {0pt}
  place(top+left,dx:x*u - offset,dy:y*u - m.height/2,box(obj))
}
#let ptitle(n,x,y,title) = {
  lab(x,y,[#n],sz:9.2pt,b:"bold",c:teal,side:left)
  lab(x+5.2,y,title,sz:8.55pt,b:"bold",side:left)
}
#let chartbase(body,h:100) = {
  set page(width:166mm,height:h*u,margin:0pt,fill:white)
  set text(font:sans,size:8pt,lang:"zh",fill:ink)
  set par(first-line-indent:0pt,leading:0pt,spacing:0pt)
  body
}
#let curve(xs,ys,pen) = {
  for i in range(xs.len()-1) {
    stroke(xs.at(i),ys.at(i),xs.at(i+1),ys.at(i+1),pen:pen)
  }
}
#let band(xs,yl,yh,c) = {
  let coords=xs.zip(yl)+xs.rev().zip(yh.rev())
  at(0,0,polygon(..coords.map(p=>(p.at(0)*u,p.at(1)*u)),fill:c,stroke:none))
}

