# Dst 延迟一小时的连续研究

[事前约定](DESIGN.md) · [开发结果](RESULTS.md) · [复核](../../docs/module-reports/continuous_alert/README.md)

面向[前轮](../hour_delay/RESULTS.md)中缺乏原始触发的事件，检验能否在 A、J、P、B 均沉默时独立补报，或恢复 A 被 J 删除的有效触发。沿用[前轮时钟与发报配对](../hour_delay/README.md)，不依据未来事件决定加报。K 代表第十二轮试验规则，正式对照仍为 A、J。时机分 q、过时风险 r、补估中心 m、半宽 h 及含站直接分类分 v 定义不变。u 取第九轮 direct25。两条直接分类器的风特征也有差别，分歧不能单独归因于台站。

同济 DeepSeek Harness 按前代开发期反馈生成十个整数，本机附加当代证据编号，验证范围后评分。每种证据先试一代，然后同一方向最多连续八代，连续四代未提升本方向排名即换向。每三小时封存一次，开发信号可触发提前封存。同一领先规则跨批不重复复核。开发数据跨批累计。模型、数据、控制进程与会话留在仓库外。

## 如何复算

Python 3.12 和[已有依赖](../early_alert/requirements.txt)。在本目录运行，CACHE、SOURCE、WORK 分别指向[第四轮](../jump_followup/README.md)、[第九轮](../async_alert/README.md)、[第十轮](../uncertain_alert/README.md)离线缓存。需要可信的逐年模型、异步输入和补估模型。第二条核对开发成绩。第三条在新目录 OUT 中检查封存排名、年度报表和逐时标量决策。第四、五条分别另存第一批与第二至四批的事后对照和不确定性，不能用于选优。测试只需公开表和合成输入。

```sh
python -B -m pytest -q test_relay.py
python -B verify_relay.py "$CACHE" "$SOURCE" "$WORK" tables/development.jsonl
python -B verify_relay.py "$CACHE" "$SOURCE" "$WORK" tables/development.jsonl "$OUT"
python -B audit_first.py "$CACHE" "$SOURCE" "$WORK" "$OUT/extra"
python -B audit_wind.py "$CACHE" "$SOURCE" "$WORK" "$OUT/wind"
```

[开发记录](tables/development.jsonl)每行一代，family 为证据编号，rows 是跨代去重后的候选，gen 从 1 开始。scores 为 null 表示某年原始触发超过 104。其余指标同[前轮](../hour_delay/README.md)，稳定性扰动对象改为直接分和已越线风险。比较早期表现时应同时检查 bad 和 jbad，不能只看合计虚警。

## 参数与证据

[参数实现](relay.py)中的 params 依次为证据编号、基底、保留风险上限、保留时机下限、保护方式、补报来源、直接分下限、加报风险上限、加报时机下限、半宽偏移、证据阈值。直接分以千分数输入，风险和时机以百分数输入。所有风险严格小于上限，时机和直接分可等于下限。

- 基底 0–3 分别为 A、J、K、J 或 K。底中两项保留条件均满足时触发。保护方式 0 不干预，1 另保留底中 v≥0.95 且 r<0.35 的时点，2 另恢复 A 中 v≥0.98 且 r<0.10 的时点，3 另恢复 A 中 u、v 均至少 0.97 且 r<0.20 的时点，4 另恢复 A 中正跳门控开启且 r<0.20 的时点。
- 补报来源 0–5 分别为所有合资格时点、四源均沉默、A 且非 J、P 或 B、非 J、正跳门控开启。补报要求来源、直接分、加报风险、加报时机及证据五项全部通过，另要求 m + h × 偏移 / 100 > −50，999 跳过偏移条件。最终将保留、保护与补报取并集，始终要求实测资格。

|编号|要求不低于阈值的量|
|---|---|
|0|u × 1000|
|1|太阳风速 × max(−Bz,0) / 1000 相对前两小时均值的增量，再乘 10|
|2|近三小时低纬台站正峰至当前变化的回落量|
|3|近三小时高纬绝对变化、低纬下降量各自的 75 分位数取小者|
|4|v 的一小时增量 × 1000，要求前后均有资格|
|5|(v − u) × 1000|

仅用[时钟对齐](../async_alert/align_data.py)后的当时可见资料。所有年份在往轮已经看过。遵循[原项目数据约定与致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。

## 四源沉默后的条件对照

第五批封存后的[增补设计](DESIGN.md)将补报来源扩到 0–10。6–10 都要求四源沉默，分别增加前一小时风场、低纬、跨纬、三者之一、风场增强或台站强响应的条件。所有来源都要通过当代证据门槛，输入格式不变。来源 0–5 逻辑不变。

第五批首次出现重复冻结。[冻结记录](tables/b0005/frozen.json)中 new 为 false，复算时应核对当时的累计计数、排名和首次入选批次。年度、事件、虚警及开关复核见[第四批](tables/b0004/warnings.csv)。

第六批同样重复冻结。运行 test_relay.py 中的 test_sixth_matched_sources 可从开发记录核对完整六来源配对、缺组、同源保留条件及排名。仅按当代实际记录配对，不从历史提案补齐。
