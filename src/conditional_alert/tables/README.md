# HIST 汇总表

[hist_year.csv](hist_year.csv) 的键为 year、rule、model，覆盖十个评价年。[hist_period.csv](hist_period.csv) 改用 period、rule、model。dev、seen、all 分别表示 2015–2021、已见的 2022–2024 和完整十年。两表来自同一套评价记录。

model 为既有对照 A 或保留系统 J。cool3 采用三小时冷却。merge24_same_raw 保持 cool3 的原始触发时刻再做 24 小时链式合并。merge24_legacy 使用各自的旧合并触发阈值，另含阈值影响。

|字段|含义|
|---|---|
|n、hours、n_eligible|全年事件数、评价时点数、满足发报资格的时点数|
|raw、raw_bad|冷却或合并前的触发数、其中未落在任一事件前 0–2 小时窗口的数量|
|issued|冷却后的实发数或合并后的链数|
|early、two|至少提前一整小时的场次、其中提前两小时的场次|
|hits、missed|命中和漏报场次。零提前只计命中|
|false、g_false、other_false|未匹配实发数、按首发落在旧正跳门控窗内和窗外的虚警数|

仅保留汇总所需的 13 个数值字段。未附原始序列、逐时触发、模型文件或事件明细。使用限制与来源见[数据和致谢](../../../DATA_AND_ACKNOWLEDGEMENTS.md)。
