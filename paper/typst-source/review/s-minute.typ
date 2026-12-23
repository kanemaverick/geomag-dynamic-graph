#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S8",[分钟级 WDC 资料与亚暴配对复核])
#sub[资料与匹配]
使用 2022 年全年各月 WDC 定值分钟均值，所有时标保持 UTC。以 $H=sqrt(X^2+Y^2)$ 表示水平场。台站中有 14 站的中心偶极磁纬至少为 60°，6 站在 50° 至 60°，4 站低于 50°。按未舍入数值计，21 站全年有效率至少为 98%。BOU 为 97.9722%，FCC 和 SHU 分别为 92.56% 和 39.96%。在分析窗口共有 19 至 24 个有效站，中位数为 23。另取 ESK 站 2022 年 3 月的 44,640 个时刻，对照同档独立提供的水平强度，最大绝对差为 0.051 nT。原文件保留一位小数。

SOPHIE EPT80 目录包含 1990—2022 年 235,122 条相位记录。#citep("20, 21") 事件和对照用同月、相同 UTC 时分的不同日期。按扩展相标记与相邻相位筛选，再无放回配对。每对先用自身基线期的平均边密度作差，再用事件变化减对照变化。重采样时每次抽取 260 个事件日，按所含事件数汇总。表 S8a 同时给出仅限共同站的重算。

#let v=csv("plots/min_effects.csv").slice(1)
#let take=(
("PRIMARY_dH_causal_r>=0.7_full2022",[差分，0.7]),
("SENS_dH_causal_r>=0.6",[差分，0.6]),
("SENS_dH_causal_r>=0.8",[差分，0.8]),
("SENS_dH_causal_abs_r>=0.7",[差分，绝对值]),
("SENS_dH_fixed_common_stations_r>=0.7",[共同站]),
("SENS_dH_exclude_sophie_star_pm90m",[剔除缺口]),
("SENS_H_level_causal_r>=0.7",[水平场，0.7]),
("BAND_High_High_r>=0.7",[高纬内部]),
("BAND_High_Sub_r>=0.7",[高纬与亚极光]),
("BAND_Sub_Sub_r>=0.7",[亚极光内部]),
("BAND_Mid_any_r>=0.7",[涉及较低纬]))
#let row(k)={
 let d=v.filter(r=>r.first()==k.first())
 assert(d.len()==4)
 let get(i)={
   let r=d.at(i)
   let f(j)=fix(float(r.at(j))*100,2,signed:true)
   [#f(14) (#f(17), #f(18))]
 }
 (k.last(),d.first().at(2),get(0),get(1),get(3))
}
#tabtitle("S8a",[边密度变化差及 95% 区间，单位为百分点])
#block[
#show table: set text(size:8.55pt)
#table(columns:(1.38fr,0.48fr,1.95fr,1.95fr,1.95fr),inset:(x:2pt,y:4.6pt),align:(left,right,right,right,right),
linehead,th[图或站对],th[对数],th[−15 至 −5 min],th[+5 至 +15 min],th[+31 至 +45 min],linemid,
..take.slice(0,7).map(row).flatten(),linemid,..take.slice(7).map(row).flatten(),lineend)
]
#note[未注明者均以差分和 0.7 为阈值。绝对值指 $|r|>=0.7$。表内 0.00 含四舍五入的极小值。末四行使用互斥站对类别。对数为事件与对照的配对数。]

#sub[目录缺口与矩阵计算]
2022 年 7 月 6 日 23 时 51 分至 7 日 12 时 30 分有星号缺测，涉及两次对照的前后 90 分钟筛选。剔除这两对后，早期事后差的 95% 区间上界由 −0.0229 变为 +0.001 个百分点。目录依赖地面台站的 SML，和被分析的站网可能存在重合，不能据此独立识别磁尾触发机制。

在 macOS 的 Accelerate 环境，单测出现矩阵运算警告，全 1 输入也可触发。对 488 对中的 4 对定向抽查，共检查 688 窗，与 Windows MKL 及逐对标量算法比对。175,939 个有效站对的相关系数最大绝对差为 $2.331 times 10^(-15)$，边分类和 40 个归档量一致。抽查不能涵盖其余事件，底层原因仍不明确。

#let ma=csv("plots/minute_stations.csv").slice(1).sorted(key:r=> -float(r.at(4)))
#assert(ma.len()==24 and ma.filter(r=>float(r.at(12))>=98).len()==21)
#let mline(i)=(i,i+8,i+16).map(j=>{let r=ma.at(j); (text(weight:"bold",r.first()),fix(float(r.at(4)),1),fix(float(r.at(12)),2))}).flatten()
#tabtitle("S8b",[2022 年亚暴研究台站。按磁纬从高到低分列，磁纬为度，年覆盖率为 %])
#table(columns:(..(0.77fr,0.8fr,1.08fr)*3),align:(..(left,right,right)*3),inset:(x:3pt,y:3.1pt),
linehead,..(th[站码],th[磁纬],th[覆盖率])*3,linemid,
..range(8).map(mline).flatten(),lineend)
#note[覆盖率以全年 525,600 个分钟为分母。例如 BOU 可用 514,942 分钟，若先舍入到一位小数会显示为 98.0%。有效站对仍按每个窗口内的实际共同样本确定。]
