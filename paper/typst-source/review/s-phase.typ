#import "design.typ": *
#import "plotstyle.typ": fix
#titleline("S2.5",[保持单站波形的循环移位对照])
#sub[短窗内的偶然对齐是否也随活动增强？]
短窗内两个独立序列也可能偶然产生很强的相关。对第 4 节的 49 场及两种对照，仍用原来的远、近窗口。要求每站最近 12 个水平模差分均有记录，且方差大于 $10^(-12)$ nT²。对每个无序站对，固定站表中排在前面的站，将另一站的序列循环右移 $k$ 格。用 $C_k$ 表示在这种相对移位下 $r≥0.7$ 的站对数，$P$ 是完整站对数。记完整站对的实测密度为 $rho_0$，独立均匀移位下的期望密度为 $mu$，两者之差为 $Q$。
$ rho_0=C_0/P, quad mu=1/(12P) sum_(k=0)^11 C_k, quad Q=rho_0-mu. $
任意两站的独立均匀移位之差对 12 取模后仍均匀，故按期望的可加性，求遍 12 种相对移位即可。零移位也在其中。各 $C_k$ 只用于逐对汇总，一般不对应某张可以同时实现的全网邻接矩阵。

#im("phasefig.pdf","三种状态的十二种相对相移下站对达标比例，越线事件与风险对照的近窗峰均集中在零相位")
#cap("S4b",[在相同的短窗内打乱站间对时。],[每个端点先按有效站对取比例，再按 49 场等权平均。负号表示等价的反向移动，−1 等同右移 11 格。站表次序任意，不能将横坐标读成传播时延。])

#let stats=csv("plots/phase_summary.csv").slice(1)
#let prow(i)={
 let name=("event","quiet","at_risk","event_minus_quiet","event_minus_at_risk").at(i)
 let score(k)=stats.find(a=>a.first()==name and a.at(1)==k)
 let values=("D0","E","D0_minus_E").map(k=>100*float(score(k).at(5)))
 assert(calc.abs(values.at(0) - values.at(1) - values.at(2)) < 1e-6)
 let b=score("D0_minus_E")
 let vals=values.map(v=>fix(v,3,signed:true))
 (("越线事件","平静对照","风险对照","事件减平静","事件减风险").at(i),..vals, b.slice(6,8).map(v=>fix(100*float(v),3,signed:true)).join(" 至 "))
}
#tabtitle("S2h",[近窗减远窗的平均变化，单位为百分点。末列为扣除移位期望后的 95% 区间])
#table(columns:(1.1fr,1.0fr,0.92fr,0.92fr,1.65fr),align:(left,right,right,right,right),inset:(x:5pt,y:4.6pt),
linehead,th[组别],th[实测 $rho_0$],th[期望 $mu$],th[差值 $Q$],th[$Q$ 变化的区间],linemid,
..range(3).map(prow).flatten(),linemid,..range(3,5).map(prow).flatten(),lineend)
#note[对 49 场联合重抽样 10,000 次。区间描述同一组匹配事件的变异。三个量逐次满足线性恒等式，区间端点不要求相加。]

#sub[分母及可解释范围]
1,911 个端点均保留，882 个端点的站对数下降。限定完整站对后，实测密度的风险对照变化差从 1.776 变为 1.794 个百分点。逐移位内积与独立快速傅里叶变换核对了 25,215,444 次站对相位判定，二者完全一致。例如第一场的首个远窗含 51 站，$C_0=146$，各移位总和为 262，移位期望为 $262/(12 times 1275)$。

事件的近窗移位期望由 2.22% 降至 2.02%。实测同步增强难以完全归于这种偶然对齐，风险对照也表现出类似的同步。循环移位保留了单站的样本、极值与循环自相关，却人为连接了首尾。各移位不能视为等可能的自然观测，本项不据此估计显著性或推断触发机制。
