#import "design.typ": *
#titleblock([补充材料],[地磁台站动态耦合与磁暴短时预警])
#block[
#set par(first-line-indent:0pt,leading:0.78em,justify:true)
#set text(size:10.4pt)
主文表 4 的误差由逐时预测计算。若只复核主要结论，可先读 S2 的事件对照、S4.1 的分块区间和 S5.1 的逐事件提前量。S12 说明如何离线复算。点击下列标题可转到对应页。]
#v(1.5mm)
#rule(c:teal,w:0.85pt)
#v(2.3mm)
#context {
  set par(first-line-indent:0pt,leading:0.24em,spacing:0pt)
  set text(size:10.6pt)
  let all = query(heading.where(level:1))
  let rows=()
  for (i,sec) in all.enumerate(){
    let dest=sec.location()
    let pn=counter(page).at(dest).first()
    rows.push(link(dest,sec.body))
    rows.push(link(dest,label(str(pn),size:9.7pt,fill:ink,weight:"medium")))
    if i != all.len() - 1 { rows.push(grid.hline(stroke:0.4pt+pale)) }
  }
  grid(columns:(1fr,10mm),align:(left+horizon,right+horizon),inset:(x:1mm,y:1.39mm),..rows)
}
#rule(c:teal,w:0.7pt)
#v(1.3mm)
#note[除单独注明外，时刻均用 UTC。文献编号与主文共用，图表另行编号。比例差的单位为百分点，指数和误差的单位为 nT。缩写与指标定义见主文第 2、3、5 节。]
