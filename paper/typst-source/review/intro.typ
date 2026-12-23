#import "design.typ": *
#titleblock([地磁台站动态耦合与磁暴短时预警],[全球 68 站与 SuperMAG 极区观测的图神经网络检验])
#align(center)[
#set par(first-line-indent:0pt,leading:0.45em)
#text(font:"STIX Two Text",size:10.7pt,fill:muted,style:"italic")[Do dynamic ground magnetometer networks improve short-range storm forecasts?]
]
#v(1.4mm)
#let author = sys.inputs.at("author",default:"")
#if author!="" {align(center,label(author,size:10.5pt,fill:ink));v(2mm)}
#block(width:100%,inset:(x:3.6mm,y:3.3mm),stroke:(top:0.75pt+teal,bottom:0.46pt+hair))[
  #set par(first-line-indent:0pt,leading:0.72em,spacing:0.7em)
  #set text(size:10.15pt)
  #label([摘　要],weight:"bold",size:10.2pt,fill:teal)　#include "abstract.typ"

  #label([关键词],weight:"bold",size:9.45pt,fill:teal)　地磁暴　磁层亚暴　地磁台站网络　图神经网络　空间天气预报
]
#v(3.8mm)
#titleline(1,[引言])
太阳风携带的行星际磁场持续南向时，日侧磁层顶的磁重联有利于太阳风向磁层输入能量。#citep("1") 在地面上，磁暴常伴随中低纬水平磁场持续减弱，而磁层亚暴的扩展则可在数分钟内显著改变高纬电离层电流。两者的时间尺度和观测指标有别。据美国国家海洋和大气管理局科学顾问委员会估计，2024 年 5 月 G5 级磁暴期间，GPS 中断造成的农业损失近 5 亿美元。#citep("1, 2")

京都 Dst 指数通常由四个低纬台站的水平磁场变化编制。#citep("3") 对称环电流增强通常使 Dst 向负值偏移，但磁层顶受压形成的电流可以在主相之前使 Dst 上升。#citep("4") 如果一次动压脉冲使许多台站同时发生变化，站间相关和图密度会立刻增加。这与台站间存在逐级传播的扰动可以产生相似的图像。能否区分二者，直接影响我们如何解释所谓的预警信号。

SuperMAG 将不同台网的观测统一到局地磁坐标系，便于比较各站的同步变化。#citep("5") Dods 等与 Orr 等用滑窗典型相关、滞后关系和社团结构分析亚暴。#citep("6–8") 在 41 次亚暴的叠加分析中，Orr 等观察到扩展开始后约 10 分钟的社团重组。#citep("8") 这一结果说明事件发生后网络可以快速变化，仍需单独检验事前是否已有可利用的信息。

已有预报研究对“图”的定义并不相同。SYMHnet 从太阳风和行星际磁场参数预报 SYM-H，GeoDGP 预报地面水平扰动，Tipán 等的图则连接单站的不同分量。#citep("9–11") Holmberg 等训练的图模型模拟 Vlasiator 数值网格的演化。#citep("12") 从上游参数直接估计亚暴发生概率也是一条独立路线。#citep("13, 14") 这些任务的输入、目标及成本基准各不相同。要判断真实站点间的相关性有多少预报价值，需让不同方法看到相同的观测，并单独改变消息传递所用的站对关系。

本文检验两个问题。第一，Dst 首次达到阈值之前，台站同步相对平静期增加多少，换成已有扰动的对照后还剩多少？第二，在观测相同的条件下，动态相关图能否通过跨站传递信息，更准确地预报未来 1 至 3 小时的 Dst？分别考察历史 Dst 即时可用、延迟一小时和完全缺失三种情形。考虑到高相关的预报仍可能滞后，本文按首次越线事件核算提前量与虚警。#citep("15, 16")

两项检验使用同一时间轴。物理分析以事件为单位，预报分析保留未发生磁暴的全部合格时段，否则无法评估虚警。另以更早一个太阳活动周的 SuperMAG 极区观测检验跨时期适用性，用分钟级亚暴与北向磁场下的动压脉冲区分不同的同步来源。

