#let ink = rgb("#162c3b")
#let muted = rgb("#485f6b")
#let blue = rgb("#164d74")
#let teal = rgb("#006c6d")
#let rust = rgb("#ad4728")
#let hair = rgb("#abc0c8")
#let pale = rgb("#d8e2e6")
#let roman = ("STIX Two Text", "Songti SC", "PingFang SC")
#let sans = ("Helvetica Neue", "PingFang SC", "Hiragino Sans GB")
#let refspot = label
#let label(body, size: 9pt, weight: "regular", fill: muted) = text(font: sans, size: size, weight: weight, fill: fill, body)
#let rule(c: hair, w: 0.52pt) = line(length: 100%, stroke: (paint:c, thickness:w))
#let doc(body, title: [地磁台站动态耦合与磁暴短时预警], short: [地磁台站动态耦合与磁暴短时预警], kind: [研究论文], code: [物理与人工智能]) = {
  set document(title: title, date: none)
  set page(paper:"a4", margin:(left:22mm,right:22mm,top:23mm,bottom:22mm),
    header-ascent: 6mm, footer-descent: 6mm,
    header:[
      #set par(first-line-indent:0pt, leading:0pt)
      #label(code, size:8.6pt, weight: "bold", fill:teal)
      #h(2.6mm)#label([/],size:8pt,fill:hair)#h(2.6mm)#label(kind, size:8.6pt)
      #h(1fr)#label(short,size:8.5pt)
      #v(2.1mm)#rule()
    ],
    footer:[
      #set par(first-line-indent:0pt,leading:0pt)
      #rule(w:0.4pt,c:pale)#v(1.8mm)
      #label([空间物理　·　复杂网络　·　机器学习],size:8pt,fill:muted)
      #h(1fr)#label([评阅稿　　#context counter(page).display("1 / 1", both:true)],size:8pt)
    ])
  set text(font:roman, lang:"zh", region:"CN", size:10.95pt, fill:ink, hyphenate:false, cjk-latin-spacing:auto)
  set par(justify:true, leading:0.83em, spacing:0.95em, first-line-indent:(amount:2em,all:true))
  set math.equation(numbering:none)
  show math.equation: set text(font:"STIX Two Math")
  show math.equation.where(block:true): set block(above:0.78em,below:0.78em)
  show heading: set text(font:sans,fill:ink,weight:"bold")
  show heading: set par(first-line-indent:0pt)
  set heading(numbering:"1.1",outlined:true)
  show heading.where(level:1): set text(size:15pt)
  show heading.where(level:1): set block(above:1.05em,below:0.77em)
  show heading.where(level:2): set text(size:12pt,fill:teal)
  show heading.where(level:2): set block(above:1.04em,below:0.58em)
  show heading.where(level:3): set text(size:10.6pt,fill:blue)
  show heading.where(level:3): set block(above:0.9em,below:0.55em)
  show link: set text(fill:blue)
  set table(stroke: none, inset: (x:4pt,y:4.5pt),align:(left+horizon))
  show table: it => {set par(first-line-indent:0pt,leading:0.52em); set text(size:9.5pt,font:roman); it}
  set list(indent: 1em, body-indent: 0.6em)
  set enum(indent: 1em, body-indent: 0.6em)
  body
}
#let titleblock(title, subtitle) = block(width:100%,above:0pt,below:5.4mm)[
  #set par(first-line-indent:0pt, leading:0.62em)
  #align(center)[
    #text(font:sans,size:21pt, weight:"bold",fill:ink)[#title]
    #v(0.5mm)
    #text(font:sans,size:12.2pt,fill:teal,weight:"medium")[#subtitle]
  ]
]
#let titleline(n, name) = {
  show heading.where(level:1): it => block(width:100%, above:0pt,below:3.6mm,sticky:true)[
    #set par(first-line-indent:0pt)
    #text(font:sans,weight:"bold",size:15pt)[#it.body]
  ]
  heading(numbering:none,level:1,bookmarked:true)[#if n!="" [#text(fill:teal)[#n#(" ")]]#name]
}
#let sub(name) = block(width:100%,above:3mm,below:2mm,sticky:true)[
  #set par(first-line-indent:0pt)
  #text(font:sans,weight:"bold",size:11.6pt,fill:teal)[#name]
]
#let cap(num, head, note, k:"图") = block(width:100%,above:2mm,below:3.5mm)[
  #set par(first-line-indent:0pt, leading:0.53em,spacing:0.3em,justify:true)
  #set text(size:9.1pt,fill:muted)
  #label([#k #num],size:9.1pt,weight:"bold",fill:teal)#h(0.75em)#text(weight:"bold",fill:ink)[#head]　#note
]
#let tabtitle(num, head) = block(width:100%,above:3mm,below:1.7mm,sticky:true)[
  #set par(first-line-indent:0pt)
  #label([表 #num],size:9.35pt,weight:"bold",fill:teal)#h(0.75em)#text(weight:"bold",size:9.6pt,fill:ink)[#head]
]
#let note(body) = block(width:100%, above:1.2mm, below:2.5mm)[
  #set text(size:8.95pt,fill:muted)
  #set par(first-line-indent:0pt,leading:0.5em,justify:true)
  #body
]
#let im(path, alt, w:100%, ht:auto) = block(width:100%,above:1.6mm,below:0pt)[
  #set par(first-line-indent:0pt)
  #align(center,image(path, width:w, height:ht, fit:"contain", alt:alt))
]
#let linehead = table.hline(stroke: 0.85pt + ink)
#let linemid = table.hline(stroke: 0.45pt + hair)
#let lineend = table.hline(stroke: 0.7pt + ink)
#let th(content) = label(content, size:9.0pt,weight:"bold",fill:ink)
#let citep(s) = super(typographic:false,text(size:9.6pt,fill:blue)[\[#context {
  for part in s.matches(regex("[0-9]+|[^0-9]+")) {
    let num = part.text
    if num.match(regex("^[0-9]")) != none {
      let dest = refspot("bib-"+num)
      if query(dest).len() == 1 { link(dest,num) } else { num }
    } else { num }
  }
}\]])
#let refrow(n,body) = [#block(width:100%,above:0pt,below:2.11mm)[
  #set text(size:10.12pt,hyphenate:true)
  #set par(first-line-indent:0pt,leading:0.64em,justify:false)
  #grid(columns:(7mm,1fr), column-gutter:1mm,label([\[#n\]],size:9.0pt,fill:teal,weight:"bold"),body)
  ]#refspot("bib-"+str(n))]
#let doi(id) = link("https://doi.org/"+id)[#id]

