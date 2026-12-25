# 台站对磁暴首次越线预警的增量

[结论和分组表](RESULTS.md) · [事前约定](DESIGN.md) · [补充诊断](SUPPLEMENT.md) · [核验记录](../../docs/module-reports/station_gain/README.md)

## 物理问题和时间尺度

- **太阳源。** 耀斑的 X 射线能改变日照侧电离层的电导和电流，引起短时地磁勾扰（SFE）。耀斑与日冕物质抛射（CME）不一一对应，抛射方向也影响能否到达地球。源区爆发和抛射方向需要太阳观测。小时均值不能直接识别分钟级勾扰。参见[澳大利亚气象局](https://sws.bom.gov.au/Educational/3/1/1)、[NASA 太阳与地球的联系](https://hesperia.gsfc.nasa.gov/sftheory/cme.htm)及[地球是否受到影响](https://www.nasa.gov/image-article/does-all-solar-activity-impact-earth/)。
- **近地响应。** 抛射到达也不保证成暴，能量输入和磁场南向分量的持续性很重要。高速流及其与慢速流的相互作用区也可引起地磁活动。环电流、极光电集流等均能影响台站。台站信号可能包含已经发生的响应，也可能与太阳风信息重复。参见 [NOAA 地磁暴说明](https://www.swpc.noaa.gov/phenomena/geomagnetic-storms)。
- **决策目标。** 给定历史 Dst 和太阳风档案，检验台站能否提示未来 1–3 个小时格的 Dst 首次越线。观测小时 t 在 t+1 才完整，净提前最多 2 小时。匹配到已发生的急始后仍可能提前预报越线。跨线后不计作预警。本研究未对跨线后的强度作预测。

## 比较设计

[训练代码](models.py)沿用 [25 个基础特征](../early_alert/sw_linear.py)。太阳风缺测 Bz、速度、密度、动压分别填 0、400、5、2。每行历史窗只用当时及更早的值。Dst 必须完整。台站输入是水平场模的小时差分，LSA 和 WMQ 的 2020 年界差分按[数据审计](../data/DATA_AUDIT_REPORT.md)屏蔽。

| 前缀或后缀 | 含义 |
|---|---|
| lr_base、g_base | 逻辑回归或图网络骨架，只开放历史 Dst 和太阳风 |
| lr_mask | 再加入当前、24 小时平均有效比例及当前六磁纬区有效比例 |
| lr_values | 在 lr_mask 上加入近期、背景、斜率、离散度、同步性和跨区对比等 12 项台站统计 |
| lr_signal | 事后补充，在 lr_values 中把 8 个标准化覆盖特征置零 |
| g_mask | 给六区节点开放各自最近 24 小时的有效比例序列，区域间无边 |
| g_identity | 开放台站值，仅有效节点自环 |
| g_static、g_dynamic | 固定磁纬相似度或过去 24 小时两区的正相关，均加单位自环并按行归一 |
| _17、_29、_43 | 单种子模型，各自在验证期定阈。无数字的图模型是三种子平均风险分，另行定阈 |

区域节点用有符号磁纬划分。静态边权为 exp(−两区平均磁纬差绝对值 / 30°)。动态边要求至少 12 个同时有效小时，常量序列不给相关边。末小时缺测节点不参与消息传递，保留其历史本地特征供读出。图网络把 24 个覆盖率和 24 个区域中位差分（除以 10 并截至 ±10）编码到 12 维，与邻居的加权表示拼接后压至 6 维，最后与基础特征联合分类。各对照共用形状、随机种子和样本顺序。该网络是独立的区域图实验，原项目 68 站图模型保持原样。

## 事后目录和时间对齐

[来源、查询时段和 SHA-256](tables/sources.csv)由 [catalog.py](catalog.py)生成。各目录均按原表 UTC，不对到达时刻另作传播拟合。以下分组只在评分后使用。

1. [Richardson/Cane 近地 ICME 表](https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm)取前三列，扰动时刻到本体起点作为可能鞘区，本体起止按等离子体和磁场估计。扰动时间可来自地面急始、航天器激波或估计，故非独立因果标签。2023、2024、2025 年按本体起点有 27、27、22 条。
2. [NASA DONKI](https://ccmc.gsfc.nasa.gov/tools/DONKI/) 的 HSS 取 eventTime，2022-12-28 至 2025-12-31 分 19 段查询。177 条中仅保留含 ACE 或 DSCOVR 的 130 条，排除 47 条仅有 STEREO A 的记录。主回放期 73 条，补充期 56 条，另有上年末 1 条。记录提交时间可能晚于事件。[SIRCAT](https://helioforecast.space/sircat) 本次下载的 Wind 记录止于 2017 年，缺少同时覆盖回放期的独立 SIR 起止和 CIR 共转复现证据。因此把 HSS 起点前 12 小时标为可能相互作用区、之后 48 小时标为高速流关联窗。它们是操作性时间窗，不足以确证 SIR 或 CIR。
3. 对事件小时 e，目录区间与 [e−5, e+1) 相交即算接触，ICME 与流两类都接触记混合。另把流窗口缩至 [起点, 起点+24 小时) 作敏感性比较。虚警用首触发小时替代 e。未匹配不等于不存在驱动，分类受目录完整度、时间误差及窗口影响。
4. [Ebre 国际地磁急变服务](https://www.obsebre.es/en/variations/rapid)和 [ISGI](https://isgi.unistra.fr/events_sc.php) 区分 SSC、SI。这里只用 SSC，保留分钟，将 e 前 24 小时内最近一次作为急始标记。无标记事件不能断定尚未开始。SFE 取所有列出等级，按所在 UTC 小时向后检查 1–3 小时。SSC 表为暂定版，SFE 的 2023 年为最终版，2024、2025 年为暂定版。感谢各观测台和 INTERMAGNET。

## 复算

Python 3.12，使用[前轮依赖](../early_alert/requirements.txt)。在本目录运行，QC、Y2025 分别指定[质控资料](../data/README.md)和[低覆盖年档](../extdata/README.md)，WORK 指向仓库外新目录。只加载自己生成的模型。主回放和补充期全套复算需要两份年档。目录会更新，先对比来源清单中的指纹。HSS 响应去除首尾空白后计算指纹。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B catalog.py "$WORK"
python -B fit.py "$QC" "$WORK"
python -B verify.py "$QC" "$WORK"
python -B infer.py "$QC" "$Y2025" "$WORK"
python -B supplement.py "$QC" "$Y2025" "$WORK"
python -B report.py "$QC" "$Y2025" "$WORK" "$WORK/tables"
python -B -m pytest -q test_gain.py
```

verify.py 只负责冻结主验证阈值，已有文件时拒绝覆盖。最后一条测试使用仓库自带汇总表与合成样例，无需大文件。未提交逐时输入、连续预测、权重或原目录。数据使用遵循[原项目约定](../../DATA_AND_ACKNOWLEDGEMENTS.md)。同济 DeepSeek Harness 协助提出台站统计量、构图、分层和审计建议，Codex 负责实验设计、代码审查与整合、训练及验收。

## 读表

- [主阈值](tables/thresholds.csv)和[补充阈值](tables/signal.csv)来自 2022 年。main、extra 分别为 2023–2024、2025。normal、station1、chain1 分别为原时序、仅台站晚 1 小时、整链晚 1 小时。cool3 与 merge24 采用不同阈值，不能把差异全部归于合并算法。
- [总表](tables/summary.csv)及[分组](tables/groups.csv)的 early 为净提前至少 1 小时，two 为提前 2 小时，hits 含零提前，mean_lead 为所有命中的净提前均值（小时），missed 为未命中，false 为虚警次数。before_ssc 和 after_ssc 只数能配到 SSC 的提前命中，等时归入后者。
- [事件](tables/events.csv)与[逐场提前量](tables/leads.csv)按 period 和 event 对齐。−1 代表漏报，0、1、2 为净提前小时。[虚警台账](tables/false_alerts.csv)列原时序下各警报的首个触发小时起点。事件的阶段、Bz 和覆盖用 e−2，虚警用首触发 t。它们描述不同对象，不能直接构成同一子组的精确率。事件分层按统一参照时点，未必等于更早发报时的状态。
- [配对](tables/paired.csv)按 model 减 reference，gains、losses 指新增与丢失的提前命中。lo、hi 是含无事件月的月分块重抽样区间，单位为百分点。sparse 提示样本或不一致对过少。另有[急变邻近检查](tables/rapid.csv)、[覆盖统计](tables/coverage.csv)和[排序诊断](tables/ranking.csv)。
