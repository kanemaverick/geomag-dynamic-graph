# 多路异步输入、断更补估与延迟发报

[结果及反例](RESULTS.md) · [事前约定](DESIGN.md) · [核验记录](../../docs/module-reports/async_alert/README.md)

## 复算

使用 Python 3.12 和[已有依赖](../early_alert/requirements.txt)。保留此前预警模块和公开表。QC、Y2025 分别指向[主期质控档](../data/README.md)和[低覆盖补充档](../extdata/README.md)。CACHE 为[第四轮](../jump_followup/README.md)仓库外缓存，需要 2015 至 2025 各年的 fit 模型。仅加载本人生成的可信文件。WORK 指向尚不存在的新目录。在本模块目录执行下列命令，第二条可独立运行，无需资料或模型。

```sh
python -B batch.py "$QC" "$Y2025" "$CACHE" "$WORK"
python -B -m pytest -q test_async.py
```

[批量入口](batch.py)用单线程数值库顺序执行构造、拟合、锁定、回放、时钟审计和配对核验，完成即退出。输出在 WORK/tables。中间特征和模型仅留在 WORK。阈值按 LF 写入，用浮点往返精度读回，数值库差异可能影响末位。

## 数据和时钟

UTC 小时 k 刚刚结束，在 k+1 发报。Dst、太阳风和台站各自截至 k−D、k−W、k−S，时差为非负整数小时。各路历史前缀完整到相应时间，恢复即补齐。固定延迟和断更均为模拟，[时钟函数](asof.py)定义如下。

| 情景 | D、W、S 或断更方式 |
|---|---|
| dst1，主要 | 1、0、0 |
| rotating，主要 | 年内从零算起，每 72 小时的相位 0、24、48 起依次让 Dst、风、台站各晚 1、2、3 小时，再追平 |
| dst2 | 2、0、0 |
| wind1 | 0、1、0 |
| station1 | 0、0、1 |
| chain1 | 1、1、1 |
| live | 0、0、0 |
| outage | 每 72 小时相位 12 起三路同时断更三小时 |

[对齐程序](align_data.py)先在年内全部完整时点计算风和台站特征，再按各路时间取值。可见 Dst 的最近 24 小时均须 >−50 nT。事件 e 为首次 Dst ≤−50 nT 且此前 24 小时均高于门槛。按全年事件计分。发报净提前 e−k−1 等于 0、1、2 时可配对，early 只计 1 和 2。过时指最后可见 Dst 之后到 k 之间已经发生越线，仍保留为负例，不用补估值改写资格。每年只评估 k−max(D,W,S) ≥59 且 k+3 在年内的时钟。

- wait 以最慢一路的时点为准，只有共同时间更新才运行。断更后跳过中间旧报。asof 用各路最新资料，每小时运行。两者沿用第四轮 ungated 的基础分、专门加报和原门槛。正跳要求绝对磁纬 ≤55° 的有效站不少于 10 个，水平场模的小时差分中位数 ≥10 nT，至少七成为正，24 小时去重。加报资格取共同可核实的 Dst 和台站时点是否在正跳起三小时内，wait 按最慢一路判断。对所有方法的虚警分层统一用 asof 的正跳时钟，时点冻结时资格也会延续。
- 旧模型 25 项基础特征中，Dst 与风按各自最近 24 小时取值，动压修正项按窗口相对位置组合，物理时刻可能错开。43 项另含 14 项台站和 4 项风特征。原始缺测沿用[既有预处理](../quiet_alert/signals.py)，与本轮额外模拟的数据晚到区分。台站为同步整组晚到，未模拟逐站不同的延迟。
- [拟合](fit_async.py)按 Y 年回放、Y−1 年验证、2012 至 Y−2 年训练。D>0 的候选小时，用可见 25 或 43 项加三路年龄，在训练折标准化后用岭回归估计从最后实测 Dst 到 k 的变化。α=10。另用同一批样本的 43 项加年龄，等权逻辑回归预测这段时间是否已首次越线。D=0 风险固定为零。有需要时单类以加一平滑处理。逻辑回归均用 L2、C=0.1 和 liblinear。
- [补估](gapfill.py)只改 Dst 窗口。hold 维持末值，trend 按过去三小时平均速度线性外推，每小时限 ±10 nT。upstream、ridge 分别用无台站和含台站的岭预测，总变化按每小时 ±30 nT 限幅后等分。四项使用相同旧警报模型，保留其专门加报，upstream 仅在补估环节剔除台站。D=0 时四项均等于 asof。
- [决策](dispatch_gate.py)在 ridge 上分别用 veto 抑制已越线概率 ≥0.50 的触发，用 protect 保留 asof 且只允许概率 <0.20 的新触发，或用 agree 取交集。guard 为带验证回退的 veto，stricter 还要求验证年无新增虚警时刻。direct25 和 direct43 在全体异步候选上按发报时钟直接分类，包含年龄，不补 Dst。相对权重和[验证锁定规则](lock_async.py)见事前约定。回退均执行 asof。固定旧门槛的对照不另做测试年配平。
- [计分](replay_async.py)中 cool3 从实际发报起满 3 小时再发。merge24 把间隔 ≤24 小时的相邻原始触发串成一条，取链内最早有效触发的提前量。每场与每条至多配一次。未配对的警报按首发时刻计虚警。空触发为原始触发时刻没有落入任何有效窗口，包含随后被冷却挡掉的触发。

## 公开表

[训练折](tables/folds.csv)和[验证决定](tables/locked.csv)中 year 是目标年，训练表的 hits 为窗口内正样本小时。锁定表含四种带回退的方法，非直接模型 threshold=2 是未用的占位值。trial 为回退前变化。[时段覆盖](tables/coverage.csv)区分可评估小时、候选小时、共同更新且具资格的小时。late_crossing 为 Dst 未收到期间已越线的候选小时，flagged 与 caught 为风险 ≥0.50 的小时和其中正确识别数。[缺口误差](tables/gap_error.csv)只按缺失终点 k 算，提供样本数、绝对误差和平方误差的和，lead_rows 为其中距发报后越线还有 1 或 2 小时的行数。

[年度警报](tables/warnings.csv)的 hours 为共同评价时钟数，g_hours 和 opportunities 按正跳时钟标记，未再筛实测 Dst 资格。g_false 和 other_false 按虚警首发是否在该范围分列，raw_bad 为全时段空触发，stale 为其过时子集，during_gap 为至少一路迟到时的原始触发数。新增、丢失和虚警时刻变化均相对 asof。[逐场表](tables/events.csv)对两主情景列出 asof 全部事件及五个对照的提前变化，−1 表示漏报。[虚警变化](tables/false_changes.csv)列相同对照的首发时刻差集。[逐场挽回](tables/restored.csv)与[年度复核](tables/review.csv)为事后诊断，不改决策。[配对表](tables/paired.csv)按 reference 分别对 asof 和 wait 做年配对。另见[时钟审计](tables/audits.csv)与[跨轮核对](tables/previous.csv)。

遵循[原项目数据约定与致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。同济 DeepSeek Harness 协助实现时间对齐、缺口补估、发报条件和独立审计。Codex 负责方案、审查、修订、训练、回放及验收。
