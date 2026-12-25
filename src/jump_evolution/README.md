# 正跳后四小时的驱动与台站响应

[结果与反例](RESULTS.md) · [事前约定](DESIGN.md) · [保守保护约定](SUPPLEMENT.md) · [复核记录](../../docs/module-reports/jump_evolution/README.md)

## 复算

Python 3.12，使用[既有依赖](../early_alert/requirements.txt)。保留同级 early_alert、station_gain、quiet_alert、jump_followup。QC 指向[主质控档](../data/README.md)，Y2025 指向[补充档](../extdata/README.md)，CACHE 为上轮仓库外缓存，WORK 为本轮仓库外新目录。只加载本人生成的模型。在本模块中以单线程运行。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Only if the previous cache is absent
python -B ../jump_followup/policies.py "$QC" "$CACHE"
python -B ../jump_followup/warning_eval.py "$QC" "$Y2025" "$CACHE" "$CACHE/tables"
```

已有第四轮的 data.npz、extra.npz、locked.csv、fit2015.joblib 至 fit2025.joblib 时跳过上面两条 Python 命令。可直接使用仓库自带的年度参照表，无需急始目录。下列最后一条为公开合成和台账测试，可以单独执行。

```sh
python -B cohort.py "$QC" "$Y2025" "$CACHE" "$WORK"
python -B fit_evolution.py "$CACHE" "$WORK"
python -B evaluate_evolution.py "$CACHE" "$WORK" "$WORK/tables"
python -B followup.py "$WORK" "$WORK/tables"
python -B conservative.py "$CACHE" "$WORK" "$WORK/tables"
python -B joint_check.py "$CACHE" "$WORK" "$Y2025" "$WORK/tables"
python -B -m pytest -q test_evolution.py
```

程序要求前轮冻结表与仓库所附版本一致（统一换行），拒绝覆盖本轮已有的冻结表。缓存与原始观测须对应同一版本，不能换用其他资料版本后直接沿用旧模型。数值库差异可能影响边界同分行。

## 时钟和样本

沿用[第四轮](../jump_followup/README.md)的年度发报限制和门控。在截至 j 的连续 24 小时 Dst 均 >−50 nT 的候选小时，绝对磁纬 ≤55° 水平场模小时差分至少 10 站有效，中位数 ≥10 nT，至少七成有效站上升。保留首个合格 j 后跳过 23 小时。输入时标为 UTC 小时起点。在 t=j+1 至 j+4 的各时段结束后发报，且仍须满足相同 Dst 门控。首次越线 e 要求 Dst ≤−50 nT 且此前 24 小时均高于门槛。

- 三小时预警对全部可用时段核算，e−t−1 为净提前小时，0 为正好在越线小时开始时命中。整链晚到再减一。冷却保留距上次保留触发至少 3 小时的时刻，链式合并把相邻间隔不超过 24 小时的触发连成一条警报，匹配时取链内最早有效触发。一条警报最多配一场，不能重复命中。
- 发展风险以从 j 至 j+24 的固定截止时间为准，仅保留完整 24 小时随访的正跳，更新时已越线者不再参与。每个先前年度只纳入年内完整标签。主要时间段和 2025 低覆盖档独立计算，不用下一年补正式标签。
- [样本构造](cohort.py)把未来距离和恢复状态单独存放。预测器只使用显式白名单列。台站晚到情景在 t=j+2 至 j+5 用截至 t−1 的台站数据和截至 t 的太阳风与 Dst，时距输入为最新站点观测距 j 的小时数。整链延迟只平移实际发报。两者不重新拟合。

## 输入和拟合

- core 输入为正跳幅度、时距、最新 Dst 及 1、6 小时差、最新南向驱动 E、过去 6 小时平均 E 与当前动压。E 为速度乘 max(−Bz,0) 再除 1000，速度用 km/s，磁场用 nT。基准动压缺测填 2 nPa，当前或六小时均值中缺测驱动按零贡献。
- wind 在 core 上加[相对 j 的 E 增量和 j 之后的有效均值](ramp.py)。变化要求两端有效，缺任一端置零，均值全缺置零。
- latitude 在 wind 上加[低中高纬变化率](latitude.py)。按绝对磁纬 ≤30°、(30°,55°]、>55° 分区，逐站累加 j 后至最新可见时点的水平场模差分并除以小时数，再取分区中位数。仅保留该段完整站。低纬减高纬 ≤−5 nT/h 标为低纬下降相对更快。
- decay 在 wind 上加[区域回落特征](decay.py)。使用绝对磁纬 ≤55°、从 j 到最新时点均有效的共同站。各站 j 后累计下降取中位数，除以时距得到平均回落速度，除以共同站 j 时差分中位数（分母下限 5 nT）得到相对回落。末两小时差分之差取中位数给出速度变化。下降为正。空组输入置零，分组统计则标缺失。
- full 包含以上所有输入，station 只去掉 wind 的两项相对驱动特征，仍保留 core。所有比较都依赖台站识别正跳。protected 与 full 共用分数，另要求当时原始基础分达到其验证阈值的一半，在满足保护条件的验证负例上单独定阈。
- [拟合](fit_evolution.py)使用 2012 至 Y−2 年各个时距合并的行，更新行等权进入随访模型，预警另按[设计](DESIGN.md)加权。每一折分别做训练期标准化。对不同结局分别拟合，分类分数不可当作校准概率。正跳可能贡献多个相关时点，配对区间以年份为重抽样单位。
- [回放](evaluate_evolution.py)读回 Y−1 年阈值，必须严格超过该验证年合格负例最高分。先核对验证计数，再独立比较 Y 年。previous 为[前轮](../jump_followup/RESULTS.md)取消强驱动限制的联合方案，base 为原始 Dst 与太阳风模型。本轮只对 previous 叠加触发。
- [随访分析](followup.py)按时距分别评价，初末时距另做同样本比较。[历史上界保护](conservative.py)和[双条件交叉核对](joint_check.py)属于事后补充，不替代验收。

## 公开表

- [阈值](tables/locked.csv)按目标回放年标识，negatives 为合格验证负例时点数，fallback 表示回退。其余计数取验证年。
- [年度警报](tables/warnings.csv)沿用[前轮字段](../jump_followup/README.md)。g 指新的正跳后 1–4 小时资格，opportunities 为有整小时提前机会的事件数。g_false 和 other_false 按未匹配警报首个原始触发时刻区分，raw_bad 为没有三小时内事件的触发小时。gained、lost、new_false、gone_false 均相对 previous。
- [事件台账](tables/events.csv)对 previous 列全量，其他方案只列提前变化，−1 表示漏报。post 标记实际提前且来自更新机会。[虚警变化](tables/false_changes.csv)按实际首发时间核对。[成对差值](tables/paired.csv)按 reference 列分别对比两种参照，ex2024 去掉 2024 年。[补充保护](tables/conservative.csv)的 added 统计额外原始触发。
- [事件标记](tables/events_flags.csv)中 age1 至 age4 三个字符依次代表驱动增强、低纬相对高纬下降更快、快速回落。y、n、m 分别为满足、不满足、缺测，空白为该时点不可发报。offset 为 e−j，0 表示未越线，−1 表示年末随访不足。[交叉检查](tables/joint_check.csv)对每个时距独立重放，signals 包括有三小时预报窗的删失样本，complete 只计全天完整者。
- [分组](tables/rates.csv)和[风险指标](tables/risk.csv)仅用完整样本，next3 为随后三小时越线数，early 为其中可净提前至少一小时的次数。vs_recovered 只限制评估对象。AP 和 AUROC 在只有一种标签时留空。[区间](tables/intervals.csv)使用固定外推分数，4vs1 是同一批第 4 小时仍符合资格者的更新差。

遵循[数据使用与致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。同济 DeepSeek Harness 协助编写驱动与分区特征、提供回落速度独立实现及审计意见。Codex 负责监督、代码审查和修改、训练及验收。未公开原始观测、逐时预测、模型或会话。
