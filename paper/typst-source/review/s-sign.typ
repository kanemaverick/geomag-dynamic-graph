#import "design.typ": *
#titleline("S2.2",[一次动压冲击怎样改变跨纬度连边])
2024 年 5 月 10 日 18 时结束的小时里，水平强度升高的站有 31 个，降低的有 12 个。高纬 9 站中有 8 站下降，中纬 14 站中 4 站下降，20 个低纬站全部升高。三组 $Delta H$ 的站间中位数分别为 −186.6、+40.4、+54.2 nT。同一时刻，LRV 的水平强度升高了约 356 nT。方向相反的共同变化会造成强负相关，单一正阈值会忽略这类站对。

#im("signfig.pdf","2024 年 5 月 10 日 18 时的 43 站相关矩阵和删除该小时增量后的矩阵",w:99%)
#cap("S2",[相关矩阵对单个增量的敏感性。],[两图行列均按绝对磁纬递减排列。右上角是 9 × 20 对高低纬站，黑框是 LRV 与全部低纬站的配对。a 使用 12 个差分，b 只用前 11 个差分，均无缺测。颜色分级边界为 $|r|=0.4,0.7,0.9$，外侧两档对应强相关。对角线不计入统计。])

#let z=csv("plots/polarity.csv").slice(1)
#let main=z.filter(r=>r.at(5)=="original_12h_raw")
#let drop=z.filter(r=>r.at(5)=="l1o_11h_min9_raw")
#let row(i)={
 let h=main.at(i)
 let d=drop.at(i)
 let times=("9 日 20 时","10 日 18 时","11 日 03 时","12 日 03 时")
 let k(r)=(r.at(12)+" / "+r.at(17),r.at(15)+" / "+r.at(19))
 (times.at(i),h.at(11),..k(h),..k(d))
}
#tabtitle("S2e",[正文图 8 的四个时刻。每格依次为强正边数与强负边数])
#table(columns:(1.36fr,0.75fr,1.15fr,1.15fr,1.15fr,1.15fr),align:(left,..(right,)*5),inset:(x:3.4pt,y:4.7pt),
linehead,table.cell(rowspan:2,align:left+horizon,th[5 月，UTC]),table.cell(rowspan:2,align:right+horizon,th[站对数]),table.cell(colspan:2,align:center,th[原窗]),table.cell(colspan:2,align:center,th[去掉峰值差分后]),table.hline(start:2,end:4,stroke:0.45pt+hair),table.hline(start:4,end:6,stroke:0.45pt+hair),
..(th[全网],th[跨高低纬])*2,linemid,
..range(4).map(row).flatten(),lineend)
#note[每个时刻都包含 180 个跨高低纬可评估站对。强正边为 $r>=0.7$，强负边为 $r<=-0.7$。峰值指站间 $|Delta H|$ 中位数最大的时刻，第二行正好为最后一个增量。]

去掉这一个增量，跨高低纬负边从 82 条降至 0，仍有 18 条正边，其中 10 条接到 GDH，只有 1 条接到 LRV。若改成保留全部时刻、只移除 LRV，则这组站对中所有正边消失，82 条负边仍在。正相关和负相关对两种干预有很不相同的响应。903 个无序站对的 $r$ 和删去末小时后的 $r$ 见 audit/s2_signed.csv。
