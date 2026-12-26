# Bz 未持续南向且 Dst 尚未明显净降时的提前预警

[实证结果](RESULTS.md) · [事前约定](DESIGN.md) · [复核记录](../../docs/module-reports/quiet_alert/README.md)

## 预测任务

同时满足下列条件时，才用台站模型替换基础触发判断。基准仍使用[上一轮](../station_gain/README.md)的 Dst 和太阳风逻辑回归。目录、越线时间和未来资料不进入发报决策。

- 截至 t 的连续 24 个完整小时 Dst > −50 nT。
- Bz 最近 3 个小时均有效，至少 1 个值 ≥0。
- Dst[t−6] − Dst[t] < 10 nT。该量是净变化，允许先上升再下降。

小时 t 表示区间起点，最早发报时刻为 t+1。事件 e 是此前连续 24 小时未越线后首次 Dst ≤ −50 nT 的小时起点。匹配时只接受净提前 0–2 小时的警报。3 小时冷却只保留距上一个保留触发至少 3 小时的触发。24 小时合并按相邻间隔不超过 24 小时连成一条警报，匹配时在链内找最早有效触发。两条警报不能重复命中同一事件。

## 模型与约束

[输入与拟合](signals.py)沿用[基础特征](../early_alert/sw_linear.py)与[台站差分处理](../station_gain/models.py)。基础包含历史 Dst、Bz、速度、密度、动压及耦合积分等 25 个特征。太阳风缺口依次填 0、400、5、2，条件判断用填补前的 Bz。训练及发报均使用完整平静期样本，不因台站缺测删行。台站取水平场模的逐小时差分，忽略缺测，空组置零。没有显式覆盖率，仍无法排除台站组成变化的影响。

| 代码名 | 发报条件内使用的风险分 |
|---|---|
| base | 原基础逻辑回归，验证段全局定阈 |
| retune | 风险分与 base 完全相同，另行选择条件内阈值 |
| low | 基础加绝对磁纬 ≤55° 台站的近期中位数、协同下降、转折、孤立负异常 |
| polar | 基础加高纬绝对扰动与低纬下降的上四分位数、二者取小的共同幅度、南北高纬共同幅度 |
| joint | 主方案，包含上述两组特征，另加低中纬最新差分中位数的正值部分及中位绝对偏差 |

拟合使用相同的 L2 逻辑回归、样本、训练标准化和类别权重，未启用的列归零。风险分未作概率校准。所有模型在条件外逐小时沿用 base，合并及冷却在整个时段统一执行。

[定阈程序](freeze.py)先复用前轮的全局基准，再在验证年内按[事前约定](DESIGN.md)筛选可行的条件内阈值。分别约束条件内和条件外虚警、整体虚警、未越线的原始触发小时数，并保护全期提前及总命中。风险分同分时一并触发。若没有可行阈值，整段使用基准。2023–2024 与 2025 使用同一份 2022 年选择，逐年回放另用各自前一年选择。验收时没有按测试虚警重新配平。

## 复算

Python 3.12，使用[既有依赖](../early_alert/requirements.txt)。在本目录运行，QC 为[主质控档](../data/README.md)，Y2025 为[低覆盖年档](../extdata/README.md)，WORK 为仓库外新目录。只加载自己生成的模型。SSC 解释是可选步骤，CAT 指向含有 ssc2023 和 ssc2024 的目录，两个文件的下载地址和指纹见[上轮来源表](../station_gain/tables/sources.csv)。可直接用前轮目录缓存。急始表版本有变化时须先核实，不能跳过指纹检查。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B train_folds.py "$QC" "$WORK"
python -B freeze.py "$WORK"
python -B replay_locked.py "$QC" "$Y2025" "$WORK" "$WORK/tables"
python -B explain.py "$QC" "$WORK" "$CAT" "$WORK/tables"
python -B -m pytest -q test_quiet.py
```

训练程序只构建截至 2022 年的特征缓存。对每个时间段重新应用 59 小时开头和 3 小时末尾的发报限制，特征窗口不跨段。定阈程序拒绝覆盖已有的 frozen.csv。测试可直接核对仓库自带的表，无需原始资料或训练。受数值库差异影响，重复运行时尤其要检查位于阈值边界的同分行。

## 表格

- [frozen.csv](tables/frozen.csv) 的 year 是回放起始年，2023 表示主方案，fallback 表示回退。
- [summary.csv](tables/summary.csv) 中 main 为 2023–2024，extra 为 2025，单一年份为向前回放。normal 为原时序，station1 仅把台站特征滞后 1 小时，chain1 将整个发报时刻推迟 1 小时。cool3 和 merge24 分别为冷却和合并。
- opportunities 统计存在合格提前机会的事件，g_early 统计在条件内实际提前命中的事件。g_two 为其中提前 2 小时的场次。fixed 是固定 e−2 满足条件的事件数，fixed_early 是该子集全部提前命中。early、two、hits、missed 统计全期，hits 包含净提前为零的命中。延迟试验按更新后的时钟计算机会，fixed 保留原参照。
- raw_bad 统计其匹配窗内没有事件的触发小时数，false 统计冷却或合并后未匹配的警报。g_false 和 other_false 按警报首次触发是否满足条件区分。new_false、gone_false 以首触发时刻逐项相对 base 核对，new_bad、gone_bad 则按原始触发小时核对。passes 仅表示达到了该段的历史次数与命中约束。区间按月重抽样，lo_pp、hi_pp 为条件内提前率差的百分点，false_lo、false_hi 为全期虚警次数差。
- [events.csv](tables/events.csv) 每行是一场事件在一种规则和时序下的结果。g_lead1 和 g_lead2 表示两个可用时点是否符合发报条件。模型列为净提前小时，−1 表示漏报，带 _g 的列表示该事件是否计入条件内提前。gains 和 losses 由模型与 base 的 _g 列逐场比较。
- [false.csv](tables/false.csv) 按未匹配警报首个原始输入小时起点取并集，模型列为 0 或 1。实际发报时刻须加 1 小时，chain1 再加 1 小时。[years.csv](tables/years.csv) 从完整时段分年汇总，保留跨年时的冷却和合并关系。
- [changes.csv](tables/changes.csv) 只列主回放冷却规则下发生改变的触发。issue 为实际发报时刻，event 为三小时预测窗内的首次越线，后者不代表冷却后一定命中。added 为 1 表示联合模型新增触发。background_margin 为联合模型的非台站项加截距再减去阈值的 logit，叠加三组标准化台站项即得 margin。该分解未改变模型或阈值。

数据使用遵循[原项目约定](../../DATA_AND_ACKNOWLEDGEMENTS.md)。同济 DeepSeek Harness 协助设计两组特征、计数程序和统计检查，Codex 负责监督、修改、训练和核验。仅提供源码、汇总指标与事件记录。
