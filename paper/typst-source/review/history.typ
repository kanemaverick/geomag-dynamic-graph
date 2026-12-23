#import "design.typ": *
#import "plotstyle.typ": fix
#import "xmetrics.typ": *
#import "metrics.typ": tags,nums
#let hx(kind)={
  let m=xm(kind)
  let w=xm(kind,thres:-100.0)
  let orig(i)=float(nums.at(if i==0{0}else{i+1}).at(5))
  let list=m.labels
  let row(i)={
    let ds=(m.mainrow)(i,3)
    let alert=(m.warn)(i)
    let er=int(alert.at(23))+int(alert.at(24))
    assert(er==int(alert.at(30)))
    let c=if kind=="blind"{
      (alert.at(8),alert.at(9),str(er),alert.at(29))
    }else{
      (fix((m.value)(i) - orig(i),3,signed:true),alert.at(8),alert.at(9),str(er))
    }
    (list.at(i),..ds,..c).map(t=>hl(i,t))
  }
  let prime()={
    let labels=if kind=="blind"{(th[命中],th[虚警],th[早报],th[迟报])}else{(th[变化],th[命中],th[虚警],th[早报])}
    table(columns:(1.82fr,0.97fr,0.97fr,0.97fr,0.97fr,0.93fr,0.68fr,0.68fr,0.68fr),align:(left,..(right,)*8),inset:(x:2pt,y:4.3pt),
      fill:(i,j)=>if j==8{rgb("#eaf3f1")}else{none},
      linehead, th[模型],th[1 h],th[2 h],th[3 h],th[$R$],..labels,linemid,
      ..range(8).map(row).flatten(),lineend)
  }
  let arow(i)={
    let from(data)={
      let a=(data.warn)(i)
      assert(int(a.at(29))<=int(a.at(9)))
      assert(int(a.at(8))+int(a.at(9))==int(a.at(7)))
      assert(int(a.at(30))==int(a.at(23))+int(a.at(24)))
      let far=if a.at(7)=="0"{"—"}else{fix(100*int(a.at(9))/int(a.at(7)),1)}
      (a.at(8),a.at(9),a.at(29),far,a.slice(22,25).join("/"))
    }
    let name=if i==8{"原动态图"}else{list.at(i)}
    (name,..from(m),..from(w)).map(t=>hl(i,t))
  }
  let alerttable()={
    show table: set text(size:8.85pt)
    let heads=(th[中],th[虚],th[迟],th[FAR],th[时效分布])
    table(columns:(1.7fr,..(0.48fr,0.52fr,0.48fr,0.68fr,1.00fr)*2),align:(left,..(right,)*10),inset:(x:2.1pt,y:3.8pt),
      linehead,table.cell(rowspan:2,align:left+horizon,th[模型]),
      ..([−50 nT，50 次首穿],[−100 nT，17 次首穿]).map(v=>table.cell(colspan:5,align:center,th(v))),linemid,
      ..heads*2,linemid,..range(8).map(arow).flatten(),..if kind=="blind"{(linemid,..arow(8))}else{()},lineend)
  }
  let summarytable()={
    let one(i)={
      let a=(m.diff)(i)
      let disp(j)=fix(a.at(j),4,signed:true)
      let seed(s)=fix((m.diff)(i,s:s).first(),4,signed:true)
      (list.at(i),seed("42"),seed("123"),seed("456"),disp(0),disp(1)+" 至 "+disp(2))
    }
    table(columns:(1.63fr,1fr,1fr,1fr,1fr,1.83fr),align:(left,..(right,)*5),inset:(x:2.2pt,y:4pt),linehead,
       th[动态图减该组],th[种子 42],th[种子 123],th[种子 456],th[集成],th[集成 95% 区间],linemid,..(4,5,6,3,2,1).map(one).flatten(),lineend)
  }
  (prime:prime,alerts:alerttable,summary:summarytable,m:m,w:w,orig:orig)
}
