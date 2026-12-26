# 正跳随访和滚动预警

[实测结论](RESULTS.md) · [事前约定](DESIGN.md) · [主回放后的检查](SUPPLEMENT.md) · [核验记录](../../docs/module-reports/jump_followup/README.md)

目标是在中低纬多站水平场模的小时变化同步正跳后，区分未来一天 Dst 首次达到 −50 nT 的事件和短暂扰动，另行核算未来三小时的预警。两个任务共享样本识别方法，24 小时风险分不参与预警。探测到的是小时代理，无法据此确定分钟急始或精确的物理起点。

## 复算

使用 Python 3.12 和[既有依赖](../early_alert/requirements.txt)，保留同级的 early_alert、station_gain、quiet_alert 模块。设置 QC 为[主质控档](../data/README.md)，Y2025 为[低覆盖档](../extdata/README.md)，WORK 为仓库外新目录。在当前模块下使用单线程 CPU 运行，只加载本人生成的模型。复核随附表和合成边界的 pytest 不需要观测或模型。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B policies.py "$QC" "$WORK"
python -B warning_eval.py "$QC" "$Y2025" "$WORK" "$WORK/tables"
python -B fetch_sc.py "$WORK"
python -B development.py "$WORK" "$WORK/tables"
python -B diagnostics.py "$WORK" "$WORK/tables" "$QC"
python -B -m pytest -q test_jump.py
```

[目录获取](fetch_sc.py)需要网络或已有的 sc2015.txt 至 sc2025.txt。使用 [Ebre 正式与暂定表](https://www.obsebre.es/en/variations/rapid)，2015–2022 年采用 d 文件，2023–2025 年采用 p 文件。逐年网址与 SHA-256 见[目录清单](tables/sources.csv)。版本不一致会停止随访统计，请核对后使用已存档版本。目录仅用于事后标注，正跳小时起点与目录起点所在小时格相差不超过一格，多个候选取距小时起点最近的正向记录。

## 模型与时钟

- [识别与训练](policies.py)沿用[前轮输入](../quiet_alert/signals.py)及[差分质控](../station_gain/models.py)。以完整小时 t 为输入，实际最早发报为 UTC t+1。年度评估各自重置边界，训练期是连续多年。合格小时包括截至当时连续 24 个 Dst 均 >−50 nT，首次越线 e 要求此前连续 24 小时高于门槛。净提前 e−t−1，整链延迟另减一。0 表示越线小时开始时命中，−1 表示漏报。
- [太阳风输入](driver.py)为 2 和 6 小时南向驱动均值、最近 2 小时相对前 4 小时动压差除以前段均值加 5、6 小时平均动压。均值缺测按零贡献，动压差按各段有效值计算，任一段全缺则置零。条件门槛直接使用未填补的 E，缺测不通过。[分区输入](response.py)取绝对磁纬 ≤30° 和 30° 至 60° 两组最近 3 小时中位差分正峰、低纬正峰相对最新差分的下降量，以及 ≤60° 有效站中负差分比例。空组置零。正跳识别使用 ≤55° 和至少 10 站，与分区输入不同。
- [随访模型](development.py)每年重新拟合，仅用从 2012 年到上一年末有完整标签的事件。amplitude 固定为初始幅度，wind 另加最新 Dst、6 小时净变化与 4 个太阳风输入，regional 再加 4 个分区输入。initial 为全部初判，paired_initial 和 update 基于截至下一小时仍未越线的同一批样本，分别使用原时点及更新时点的数据。训练时也按相同标准限制。只有一种标签时使用 (阳性数+1)/(样本数+2)。vs_recovered 只限制评价集。无正例或无负例时不报 AP、AUROC。
- [三小时预警](warning_eval.py)对年份 Y 用 2012 至 Y−2 年所有候选小时训练，按 Y−1 年阈值发报。base 采用 Dst 与太阳风 25 项，joint 为[前轮双条件](../quiet_alert/README.md)替换式对照。solar 在基础上增加 4 项太阳风输入，joint_jump 再加入前轮 10 项台站和本轮 4 项分区输入，ungated 复用 joint_jump 分数，仅取消 E 限制。固定规则 fixed_rule 不用学习分数加报。除 joint 以外的新规则均保留全部基础触发，只能在正跳当时和随后两小时加报。同样用于筛查机会的正跳信号已经依赖台站。
- 验证年按[前轮规则](../station_gain/verify.py)从最多 104 个触发小时内的候选阈值中依次最大化提前数、命中数，再最小化虚警、触发数并取较高阈值。基础虚警上限按 cool3、merge24 分别为 10、5。cool3 保留距上次保留时刻至少 3 小时的触发，merge24 将相邻间隔不超过 24 小时的触发合并，链内取首个可匹配的触发。每条警报与每场事件最多匹配一次。加报分数的 0.99 是类别加权分类器的门槛，不能解读为 99% 的成暴概率。
- [补充诊断](diagnostics.py)用相同冻结分数和验证规则进行取消 E 限制的配对比较。先检查全部原验证计数，再核对完整模型与主回放的一致性。区间按年份固定外推分数配对重抽样，未对资料修订、模型选择或再训练误差建模。

## 表格口径

- [随访](tables/jumps.csv)中 offset 为 e−j，0 表示 24 小时未越线，−1 表示随访不足。recovery 只为未越线者判定。[补充表](tables/checks.csv)的 shape 则对所有符合更新条件的样本检查回落，next3 为 j+2 至 j+4 越线，early 为 j+3 至 j+4 越线。shape 的统计含未来信息，禁止用来预测这些结局。
- [冻结表](tables/locked.csv)每行是回放年对应的验证年计数，fallback 表示回退，固定规则行的 threshold 仅为基础阈值。[警报表](tables/warnings.csv)中 on_time 为准时，station1 将台站特征和正跳资格推迟一小时，chain1 将所有警报时刻推迟一小时。后者仍以原始输入时刻判断资格。opportunities 表示存在至少提前 1 小时机会的事件数，g_early 为从合格时刻实际提前命中的场数。fixed 为 e−2 在机会内的场数，fixed_early 为该子集所有提前命中。raw_bad 统计不对应事件的原始触发小时，g_false 与 other_false 按未匹配警报首个触发是否在机会内区分。
- [事件台账](tables/events.csv)对 base 列出全部事件，其他方案只列提前量或命中状态变化的事件。post 标记实际提前命中是否来自机会内。[虚警变动](tables/false_changes.csv)按实际首发时间与 base 比较。[年度配对表](tables/paired.csv)为相对 base 的差值，annual_pass 进一步要求每年机会内外虚警、原始空触发都不增。其余表见[结果](RESULTS.md)。

遵循[原项目数据使用约定及致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。同济 DeepSeek Harness 辅助构建太阳风和分区特征、独立核算随访并审查方案。Codex 负责方案、代码审查与修改、训练和核验。仅提供源码、汇总和事件记录。
