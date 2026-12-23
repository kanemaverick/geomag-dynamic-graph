#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S8.3",[北向磁场下的动压脉冲与空间对照])
#sub[时间轴、分量和选站]
密歇根大学事件包给出动压脉冲的秒级时刻、上游参数和地面站点的局地磁北 $N$、磁东 $E$、垂直向下 $Z$ 分量。#citep("22, 23") 这里取脉冲所在的 UTC 分钟为零。按 $[-35,+25]$ 分钟的三分量完整度选站，至少 55 分钟，同分按站码排序。36 场的站数中位数为 66。每个 20 分钟窗各站对取共同完整的样本，差分需要相邻两分钟均有效。逐场平均 −10 至 −5 和 +3 至 +8 分钟的边密度，再取两期差。该对照没有额外的静日项。

矢量对照以 $bold(u)_i=(Delta N_i,Delta E_i,Delta Z_i)$ 为三分量序列，在每对的共同有效时刻上对每个分量单独去时间均值，得 $bold(v)_i$。使用
$ r_(i j)^("vec")=(sum_t bold(v)_(i)(t) dot bold(v)_(j)(t)) / sqrt((sum_t norm(bold(v)_(i)(t))^2) (sum_t norm(bold(v)_(j)(t))^2)). $
它同时要求三分量方向和时间变化相似。坐标在各站的局地磁场基底下定义，未旋转到统一的地心直角坐标。

#let z=csv("plots/pulse_summary_metrics.csv").slice(1)
#let cols=(
("main_dN_r07",[磁北增量，0.7]),("dN_r06",[磁北增量，0.6]),("dN_r08",[磁北增量，0.8]),
("cm_removed_r07",[逐分减站间中位数]),("drop_max_min_r07_j16",[去峰值，至少 16 对]),("drop_max_min_r07_j17",[去峰值，至少 17 对]),
("nez_vec_r07",[三分量矢量]),("dE_r07",[磁东增量]),("dZ_r07",[向下增量]),
("lat_auroral_lt70_r07",[低于 70° 内部]),("lat_polar_ge70_r07",[至少 70° 内部]),("lat_cross_r07",[跨 70° 站对]),
("sec_dayside_r07",[日侧内部]),("sec_nightside_r07",[夜侧内部]),("sec_cross_r07",[昼夜跨区]))
#let row(k)={
 let r=z.find(v=>v.first()==k.first())
 let g(j)=fix(100*float(r.at(j)),2,signed:j>=6)
 (k.last(),g(2),g(4),g(6),[ #g(7) 至 #g(8)],r.at(13)+" / "+r.at(1))
}
#tabtitle("S8f",[36 场压力扰动的同步变化。前后均值为 %，差与区间为百分点])
#table(columns:(2.25fr,0.84fr,0.83fr,0.83fr,1.56fr,0.86fr),inset:(x:3pt,y:3.7pt),align:(left,right,right,right,right,right),
linehead,th[定义或站对],th[冲击前],th[冲击后],th[后减前],th[95% 区间],th[上升场次],linemid,
..cols.slice(0,9).map(row).flatten(),linemid,..cols.slice(9).map(row).flatten(),lineend)
#note[除单列阈值外均为 0.7。去峰值指逐窗移除 $|Delta N|$ 的站间中位数最高的一个时刻。差值按未舍入数字计算。以事件为单位自举 10,000 次。]

对每次脉冲分别将各站的 60 个 $Delta N$ 样本独立循环移位，重复 200 次。移位后平均前后差为 −0.002 个百分点。原估计超过 200 次替代试验的均值差，单侧加一修正为 $1/201$。随机相移同时打乱脉冲和缓慢趋势的对齐，无法区分共同外力与跨站传递。
