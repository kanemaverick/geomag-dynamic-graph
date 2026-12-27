# 正跳后的剩余时间与冷却管理

[主要结果](RESULTS.md) · [训练前约定](DESIGN.md) · [事后补充约定](SUPPLEMENT.md) · [核验记录](../../docs/module-reports/jump_clock/README.md)

## 复算

Python 3.12，使用[既有依赖](../early_alert/requirements.txt)。保留同级 early_alert、station_gain、quiet_alert、jump_followup 和 jump_evolution 模块。QC 为[历史质控档](../data/README.md)，Y2025 为[低覆盖年档](../extdata/README.md)。CACHE 为[第四轮](../jump_followup/README.md)的仓库外缓存，PRIOR 为[第五轮](../jump_evolution/README.md)仓库外缓存，WORK 为本轮仓库外新目录。只加载本人生成且版本匹配的模型。

如果缺少缓存，先按以下命令重建所需部分。已有第四轮的 data.npz、extra.npz、locked.csv、fit2015.joblib 至 fit2025.joblib 和第五轮各年度的 input 文件时跳过三条 Python 命令。无需重训第五轮模型或下载急始目录。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B ../jump_followup/policies.py "$QC" "$CACHE"
python -B ../jump_followup/warning_eval.py "$QC" "$Y2025" "$CACHE" "$CACHE/tables"
python -B ../jump_evolution/cohort.py "$QC" "$Y2025" "$CACHE" "$PRIOR"
```

在本模块运行以下命令。定阈程序拒绝覆盖已有的 locked.csv，末行测试可单独使用仓库自带的表，无需缓存或原始观测。

```sh
python -B clock_data.py "$QC" "$Y2025" "$PRIOR" "$WORK"
python -B fit_clock.py "$CACHE" "$WORK"
python -B replay_clock.py "$CACHE" "$WORK" "$WORK/tables"
python -B timing_report.py "$WORK" "$WORK/tables"
python -B protected.py "$CACHE" "$WORK" "$WORK/tables"
python -B check_clock.py "$WORK" "$WORK/tables"
python -B -m pytest -q test_clock.py
```

## 滚动预测

[时点构造](clock_data.py)沿用[第四轮探测方法](../jump_followup/policies.py)。截至 UTC 小时 j 连续 24 小时 Dst >−50 nT，在绝对磁纬 ≤55° 台站中至少 10 站水平场模的小时差分有效，差分中位数 ≥10 nT，至少七成有效站上升。按序保留首个合格小时，之后 23 小时不重复取样。每年重启，首 59 小时和末 3 小时不发报。

- 正跳当时和其后 23 个小时，每次仅在最新小时 t 及此前 23 小时 Dst 都 >−50 nT 时更新。e 为此前连续 24 小时均高于门槛后首次 Dst ≤−50 nT 的小时。使用完整小时资料，最早发报时刻 t+1。预测类别按 e−t 划分，净提前为 e−t−1。第一个区间实际覆盖从发报时刻起 0、1、2 小时的越线。
- [标签](horizon.py)每小时重新检查未来 24 小时。0 表示未越线，1、2、3 分别对应 1–3、4–6、7–24 小时。−1 表示年末随访不足或有缺测，四分类排除，三小时核算单独用完整短窗。全年度 Dst 另有连续性和无缺测要求。
- [第五轮特征](../jump_evolution/README.md)时间窗延长至最新时点。wind 使用正跳幅度、站点观测距正跳的时距、最新 Dst 与 1、6 小时差、最新南向驱动及 6 小时均值、动压、驱动增量与正跳后均值。full 再加低中高纬变化率、回落速度、比例和速度变化。尚无正跳后观测时相应项置零。两者都用台站识别正跳，差异仅检验新增的六个特征。
- [拟合](fit_clock.py)按年度向前滚动。训练至目标年 Y−2 年末，Y−1 年验证。输入白名单不含任何未来标签。各条件模型分别在训练风险集上标准化，L2 逻辑回归 C=0.1，不加类别权重。prior 是训练类别计数加一后归一化的比例，direct 用全部输入直接四分类。训练标签只有一种时返回加一平滑频率。
- [条件风险](hazard.py)依次从训练风险集移除已经在更近区间越线的行。三个模型对每个新时点同时评分，不需要等待未来结局。令 h1、h2、h3 为各段条件风险，短期 S=h1，中期 M=(1−h1)h2，远期 L=(1−h1)(1−h2)h3，未越线分数为剩余质量。
- [风险评估](timing_report.py)统计每个时距段的一对其余平均精度 AP、AUROC、Brier 分数和固定分箱校准。四类 Brier 为各类平方误差之和的均值。对三个越线分数重新归一，取最大者作为条件分段。另用每段训练期 e−t 中位数代表该段，预测条件累计质量首次达到一半的代表值作为等待估计。若某段没有训练样本，用段中心。条件误差只在实际越线行计算。提前与误差的时间原点相差 1 小时，但预测和实测同时平移不改变误差。

## 候报和发报

直接参照 previous 为[第四轮](../jump_followup/RESULTS.md)取消强驱动限制的联合方案，base 为原始 Dst 和太阳风模型。各方案仅修改正跳窗口内的原始触发，之后对全年重新冷却。主方案 full 及 wind、direct 对照采用同一规则。

1. 若 M+L>S 且 M+L≥0.20，内部标记为候报。此时 S<0.20 才暂缓参照触发。每小时重新判断，不对上一小时的候报自动补发。
2. 若 S≥0.50、S≥M+L，且严格超过上个验证年所有机会中未来三小时没有越线的最高 S，允许加报。没有验证负例时不加报。hold 只暂缓，add 只加报，short_only 仅按 S 决定暂缓和加报，不使用中远期限制。
3. 验证年若有新增虚警时刻、总命中或提前数减少、空触发增加或触发超过 104 个小时，则回退至 previous。[锁定表](tables/locked.csv)按目标回放年记录，trial 列为回退前相对参照的变化，其他计数为回退后的验证结果。浮点数使用 round_trip 读回。
4. [全年回放](replay_clock.py)中 cool3 只保留距上次保留时刻至少 3 小时的触发。merge24 将相邻间隔不超过 24 小时的触发连成一条警报，取链内最早可匹配的触发。每条警报和每场事件最多匹配一次。station1 的正跳和台站更新晚一小时，太阳风及 Dst 仍到最新小时。chain1 整链推迟一小时，净提前再减一。两种延迟均不重调阈值。
5. [阻塞审计](interference.py)检查原始 e−3 或 e−2 触发存在但未保留提前命中的事件。仅适用于固定冷却。链式合并表中 blocked 的零是占位。[分来源保护](protected.py)保留第四轮在基础策略之外新增的触发，另行对照。原回退仍有效，并在上一验证年重新检查。

## 表格

- [时间误差](tables/timing.csv)中 events 为有越线的更新行数，bias 为估计减实测。jump 为正跳当时每次一行。各时点分组见[分段指标](tables/bands.csv)、[混淆](tables/confusion.csv)、[校准](tables/calibration.csv)。[配对差](tables/risk_deltas.csv)取完整模型减对照，按年份重抽样 5,000 次。
- [全年警报](tables/warnings.csv)沿用[第五轮字段](../jump_evolution/README.md)。g 指新的 24 小时可更新范围，opportunities 为至少存在一次可整小时提前机会的事件数。watch 为满足远期条件的时点数，即使回退也记录，不能当作已发警报。held 和 added 是相对 previous 的原始触发差异，base 行仅表示差集。held_bad 为删去的空触发，held_timely 为删去的原本可整小时提前的触发。是否实际丢失提前由 lost 给出。
- [逐场变化](tables/events.csv)对 previous 列全量，其他方案只列提前或阻塞情况发生变化的事件。−1 表示漏报，post 指机会内提前。[动作](tables/actions.csv)与[虚警变化](tables/false_changes.csv)按实际首发时间核对。possible_h 是该触发不考虑冷却的净提前，−1 为空触发。[配对表](tables/paired.csv)按 reference 分别与两组参照比较，ex2024 去掉 2024 年。
- [阻塞案例](tables/blocked.csv)中 actionable 表示阻塞触发在本轮可修改窗口。补充检查见[保护计数](tables/protected.csv)、[保护事件变化](tables/protected_events.csv)与[配对](tables/protected_pairs.csv)。[双条件样本](tables/dual_signal.csv)和[案例](tables/examples.csv)只提供少量事件诊断，不包含原始观测。

遵守[原项目数据约定与致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。同济 DeepSeek Harness 协助编写标签、条件风险与阻塞核算并独立审计设计。Codex 负责监督、代码审查、拟合、实证和验收。
