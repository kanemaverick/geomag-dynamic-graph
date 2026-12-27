# 在数据迟到时预测首次越线

[结果与逐年对照](RESULTS.md) · [冻结方案](DESIGN.md) · [核验记录](../../docs/module-reports/arrival_delay/README.md)

## 复算

在本目录下使用 Python 3.12 和[原有依赖](../early_alert/requirements.txt)。QC 与 Y2025 指向[主期质控档](../data/README.md)及[补充档](../extdata/README.md)。按[第四轮](../jump_followup/README.md)、[第六轮](../jump_clock/README.md)和[第七轮](../jump_escalation/README.md)生成仓库外缓存 CACHE、CLOCK、BATCH。依次需要各年 fit 模型、各年 data 与 fit 文件、各年 batch 模型与 new 输入。只加载自己生成的可信文件。WORK 指向尚不存在的新目录。

```sh
python -B batch.py "$QC" "$Y2025" "$CACHE" "$CLOCK" "$BATCH" "$WORK"
python -B -m pytest -q test_arrival.py
```

[批量入口](batch.py)逐步执行训练、验证锁定、回放、标签审计、等台站延迟对照和逐场核算，单线程数值运算，结束后退出。输出在 WORK/tables。第二条命令可以单独运行，用公开表和合成输入核验，无需本地缓存。阈值文件按 LF 保存，跨平台复现时数值库差异可能影响阈值末位。仓库只提供代码、说明、汇总及事件台账。

## 实际可见时间

UTC 小时 t 为最新完整 Dst 与太阳风的小时起点，站点最多可见至 t−s。发报在 t+1+d，预测 e 在发报小时至后两小时内首次越线。e 指 Dst ≤−50 nT 且此前 24 小时均高于该值。发报时与 e 同小时记为 0，提前至少一整小时才计入 early。无法从源档恢复真实到达时间。

| case | 训练 (s,d) | 回放 (s,d) |
|---|---|---|
| on_time | 0,0 | 0,0 |
| station1 | 1,0 | 1,0 |
| chain1 | 0,1 | 0,1 |
| chain2 | 0,2 | 0,2 |
| both | 1,1 | 1,1 |
| under_chain | 0,1 | 0,2 |
| under_both | 1,0 | 1,1 |
| under_station | 0,1 | 1,1 |

表中训练时钟适用于新拟合项。两套旧参照始终复用原模型、阈值和回退。压力情景仅变动输入和实际发报时间，保持所列训练情景的验证决定。每年重启，t 至少为年内第 60 个小时，t+d+3 必须在同年。评估分母保留全年越线，含无法预警的年初事件。t 及此前 23 小时 Dst 均须高于 −50 nT。不可删除 t 后已越线但未收到更新的候选。

正跳沿用[第六轮定义](../jump_clock/README.md)。在可候选小时 j，绝对磁纬 ≤55° 的有效站至少 10 个，水平场模的小时差分中位数 ≥10 nT，至少七成为正，24 小时去重。更新范围是 j+s 至 j+s+23 内的候选 t。资料只有小时分辨率，正跳为统计筛选条件，无法据此判定太阳源或物理起始。

## 拟合和决策

[训练](arrival_data.py)对年份 Y 使用 2012 至 Y−2 年，Y−1 年[选择阈值](lock_arrival.py)，Y 年[回放](replay_arrival.py)。新拟合均采用训练期标准化和 L2 逻辑回归，C=0.1，lbfgs。对整段模型，未命中及净提前 0、1、2 的训练权重为 1、6、12、12，按训练均值缩放。加权分数不作校准概率解释。正跳局部模型训练同一二分类目标，样本等权。

- previous 沿用第四轮 ungated，以 Dst 和太阳风为基础，在正跳可见后的前三个小时允许联合分数加报。seventh 沿用第七轮 low_normal。二者组成当时已知的参照。
- retune 重选旧基础分的门槛。wind、joint、bridge 分别对 25 项 Dst 与风、43 项含台站、53 项含补偿输入重训。blend 对旧基础和 bridge 等权平均。replace 只在更新范围内以 bridge 替换。strict 对 bridge 增加验证年不得出现新虚警时刻的要求。前三种重训使用相同设置。旧基础分还沿用旧求解器。
- [补偿项](bridge.py)使用最近 6 小时。低中纬站绝对差分衰减率和末次符号均值，高纬站符号持续比例和衰减率，南向驱动近期增强量和占比，动压近期变化和 Dst 斜率，以及两项站点与当前风或动压的交互。衰减率为绝对差分的负斜率除以均值加微量常数，近期为最后两小时相对六小时均值。按有效样本计算，末次取最近有效值，空组补零。台站和风各自按可用时钟截断。
- jump10、jump16、jump26 依次用第六轮前十项、全十六项、再加上述十项。前十项仍含正跳幅度与年龄。更新范围内，局部分数低于 0.20 时暂缓原基础触发，保留专门加报。暂缓不启动冷却，之后逐小时重评。jump_add 再允许高分加报。完整门槛和回退见[冻结约定](DESIGN.md)与[验证表](tables/locked.csv)。fallback 为真时执行 previous，表内 trial 字段记录回退前表现。
- [计分](dispatch_score.py)中 cool3 从上次实际发报起满三小时方可再报。merge24 把间隔不超过 24 小时的相邻原始触发连成一条，取链内最早有效触发的提前量。每场与每条最多配一次。虚警按未配对警报的首发时刻计，按该时刻是否处于正跳更新范围分组。raw_bad 按所有未落入事件窗口的原始触发小时计，含冷却过滤的触发。stale 是其中已越线的子集。
- [年度台账](tables/warnings.csv)包含全部模型。g_hours 为正跳更新候选小时，opportunities 为有至少一整小时提前机会的事件数，g_early 为在该范围内提前命中的场数。gained、lost、new_false、gone_false 均相对同延迟 previous。[事件表](tables/events.csv)对两种主延迟列出 previous 全部事件，另列五种策略有变化的提前量，−1 表示漏报。latest 和 station 是可见小时起点。相同范围的[虚警表](tables/false_changes.csv)列首发时刻差集。
- [训练折](tables/folds.csv)、[标签统计](tables/labels.csv)、[边界核对](tables/boundary.csv)、[两套参照的年度配对](tables/paired.csv)支持复算。passed 要求至少两个年份提前场次增加，每年提前和总命中均不减少，每年正跳范围内外虚警及空触发均不增加。逐场挽回、同龄台站比较和多重筛选诊断见结果页。

遵循[原项目数据约定与致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。同济 DeepSeek Harness 协助编写特征和独立审计并复核方法，Codex 负责方案、修改、训练、验收及交付。
