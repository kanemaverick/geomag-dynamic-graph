# 缺失 Dst 补估区间、过早触发与多年虚警控制

[实测结果与反例](RESULTS.md) · [事前约定](DESIGN.md) · [补充约定](SUPPLEMENT.md) · [核验记录](../../docs/module-reports/uncertain_alert/README.md)

## 复算

本目录使用 Python 3.12 和[已有依赖](../early_alert/requirements.txt)。保留此前预警模块和公开表。CACHE 指向[第四轮](../jump_followup/README.md)的年度 fit 模型，SOURCE 指向[第九轮](../async_alert/README.md)的仓库外缓存，需要各年 raw 输入与各情景年度模型。只加载本人生成的可信文件。缺失时按前轮说明由[主期质控档](../data/README.md)和[补充档](../extdata/README.md)重建。WORK 为尚不存在的输出目录。

```sh
python -B batch.py "$CACHE" "$SOURCE" "$WORK"
python -B -m pytest -q test_bands.py
```

[批量入口](batch.py)用单线程数值库顺序执行拟合、锁定、回放、损失追查、关闭加报的补充检查，结束即退出。汇总写到 WORK/tables。第二条单独运行即可检查公开表与合成边界。锁定表按 LF 写入，阈值以浮点往返精度读回。

## 输入和标签

- 发报在 UTC 小时 k 刚结束的 k+1，Dst、太阳风和台站各自截至 k−D、k−W、k−S。主情景 dst1 和 dst2 只有 Dst 晚 1 或 2 小时。chain1 三路均晚一小时。rotating 每 72 小时分别从相位 0、24、48 起让 Dst、风、台站各断更三小时，outage 从相位 12 起共同断更三小时。缺口年龄逐时从 1 增到 3，恢复即补齐。年内从零算起。沿用[上轮边界与可见性](../async_alert/README.md)，没有实际发布和接收日志。
- 最新实测 Dst 及前 23 小时均须 >−50 nT。全年事件 e 为首次 Dst ≤−50 nT 且此前 24 小时均高于门槛。净提前 e−k−1 在 0、1、2 小时内有效，1、2 小时计入 early。所有新方法只改 D>0 的候选。正跳分层沿用上轮的实测三小时加报范围，按虚警首发时刻分内外。
- [拟合](fit_bands.py)按目标年 Y、验证年 Y−1 和训练期 2012 至 Y−2 年划分。含站组 station 复用上一轮岭模型，wind 组保留 25 项基础与 4 项额外风特征，仅去掉 14 项台站输入，两组都加三路延迟。训练集标准化，岭回归 α=10。目标为未到达的 Dst 总变化，中心值按每小时 ±30 nT 限幅。两组中间缺口线性分配。独立复核了训练行数与前轮一致。
- [误差库](residual_band.py)用 2013 至 Y−2 年逐年前推的缺口终点误差。2013、2014 年共用只在 2012 年训练的先导模型。之后每个 Z 年用截至 Z−2 年的模型。按缺口小时和中心值是否 ≤−30 nT 分组，少于 40 条先退同龄、再退全体。半宽为历史绝对误差排序第 min(n,ceil(0.90(n+1))) 小，端点不再截断。区间是经验误差范围。
- [时机标签](lookahead.py)以实际发报到下一场的距离划分。分类器只在同一历史库中未来 24 小时完整且有越线的时点训练，用 0–2 小时对比 3–23 小时。输入为补估末值、总变化、末次实测、一和三小时实测差分、当前南向驱动和近三小时驱动和、动压及缺口年龄。等权标准化 L2 逻辑回归，C=0.1，单类用加一平滑。使用时全部缺口候选都打分，无需知道将来是否有事件。不能将该分数解释成无条件成暴概率。

## 警报方法

asof 为上一轮各路最新资料的异步基准。guard 和 veto 分别为上轮主方案和去掉验证回退的风险拦截。以下后缀用于 station 和 wind 两组，前缀仅表示补估和衍生量的输入。两组共用第四轮基础分和专门加报。额外的 [no_addon](tables/no_addon.csv) 检查在运行时全部关闭专门加报。

| 后缀 | 决策 |
|---|---|
| point | 以补估中心重算旧警报 |
| band | 中心和两个端点三者均发或均不发则按一致结果执行，有分歧时保持 asof |
| stale_only | 在 band 上暂缓中心值 ≤−50 nT 的触发 |
| phase_only | 在 band 上暂缓时机分低于 0.50 的触发 |
| timed、fixed、filter | 分别在 point、band、asof 上同时执行上述两项暂缓 |
| one、three、reserve | 在 fixed 上用过去一或至多三个验证年选择时机门槛，reserve 另要求验证虚警累计至少少 1 次 |
| wind_matched | 去站补估组沿用 station_three 的时机门槛与回退决定 |

[策略](policy_bands.py)在数据可见时逐时判断，暂缓不启动冷却。主方案 station_three 的[多年门槛](rolling_cap.py)要求所用各验证年相对同年 asof 提前及命中不减，正跳内外虚警、空触发均不增，且原始触发 ≤104。每个历史验证年用其下一年度的模型和误差库打分，禁止用当前模型倒算早年的验证成绩。无可用门槛时回退 asof。cool3 自上次实际发报起满三小时方可再报，merge24 以原始触发相邻间隔不超过 24 小时串联，取链内最早有效触发的提前量。每场与每条最多配一次。虚警为未配对的警报。

## 公开表与核对

- [训练折](tables/folds.csv)与[区间统计](tables/intervals.csv)只列汇总。区间表按 group 分组，all 是全部缺口候选，deep 为补估中心 ≤−30 nT，early 为实际整小时提前窗，near、soon、later、none 需要完整随访，分别为 0–2、3–5、6–23 小时及 24 小时内没有事件。各组有重叠。covered 为区间内样本量，width、abs_error 为总宽度与绝对误差和，time_pass 为时机分 ≥0.50 的小时数。
- [验证表](tables/validation.csv)按验证年列出相对 asof 的差，raw 是触发总数。[锁定表](tables/locked.csv)按目标年列出选择，cut 为 −1 表示回退。[独立检查](check_lock.py)另算全部决定。
- [年度台账](tables/warnings.csv)含所有对照。raw_bad 是不在有效窗的原始触发小时，soon、later、none、edge 将其按未来距离或年末随访不足拆开。stale 是最近实测之后到发报之前已越线的原始触发，可与 none 或 edge 重叠。blocked 为原始触发能提前但实际未获整小时匹配的场数。g_false 是正跳时段内虚警。新增丢失和首发时刻差均相对 asof。
- [逐场表](tables/events.csv)对两主情景列全量 asof 与六个比较方案的变化，−1 为漏报。[虚警变化](tables/false_changes.csv)同范围列出首发差集。[损失追查](tables/losses.csv)只追查主方案在 3 小时冷却下提前量变差的案例，记录原有效时刻能否通过区间决策、中心值与时机门槛，以及有无稍后的过时虚警。
- [配对表](tables/paired.csv)按年度分别对照 asof 与 guard。[同门槛对照](tables/matched.csv)另比较关闭专门加报前后主方案相对 wind_matched 与 asof 的变化。[回放](replay_bands.py)与[独立匹配](reasons.py)分别按警报和事件核算。

遵循[原项目数据约定与致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。同济 DeepSeek Harness 协助编写误差区间、时机标签、多年选择与独立核验。Codex 负责方案、审查、修订、拟合、回放和验收。
