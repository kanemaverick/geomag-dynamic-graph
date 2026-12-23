# 2005 年历史回放复现

## 仅用随附证据离线复算

在证据目录执行以下命令。使用 Python 3.13.7、NumPy 2.3.3，脚本只读 CSV 和压缩 CSV，不联网，不需要原始台站数据。校验使用 Python assert，请保留断言。

```sh
python -B src/offline.py .
```

脚本从分区站数、分子与分母重建 D、S 和活动度参照，从事件起点重新派生标签，并用二分搜索和按块分组的累计计数独立核对 AP、AUC、全部 5,000 次重采样区间、发报阈值与命中。再按配对记录验证事件差和日簇、月簇区间。结果见 offline.log。

## 从源数据重建

将脚本放在工作目录 src，保留 frozen。另备 basdata 的 raw/Shore-ds07.nc、processed/polar.npz 和 UCL 的 SOPHIEdataset.csv。环境另需 netCDF4 1.7.2。按顺序运行，只有最后两步用到事件目录。

```sh
python -B -m unittest discover -s src -v
python src/scores.py
python src/performance.py SOPHIEdataset.csv
python src/case.py SOPHIEdataset.csv
python -B src/offline.py replay_results
```

只在数据工作区生成 replay_results/cache.npz 中间缓存。frozen 中保留网络、分箱、聚合和检验函数的原始版本。y2005.py 仅调整目录脚本的年代和输出位置。

## 文件口径

* scores.csv.gz 为全部五分钟发布端点。UTC 采用 Z 后缀。legal 是年界合格，known_legal 额外要求目录状态可辨，eligible 要求 S 可用。y 为未来开闭区间 (t,t+15 分] 的孤立扩展起点指示，lead_min 为正例分钟数。过界标签留空。S 或 activity 空格表示缺测，比较须按 eligible 取相同样本。
* support.csv.gz 自 01:05 起保存两区实际参与站数、有效无序站对数、正边数，以及全网绝对差的第 90 百分位。可以还原分数，没有单站原始观测。score_audit.json 和 monthly_input.csv 提供逐月核验、未来值扰动与环境。catalog.json、events.csv、exposure.json 提供目录信息、逐事件发布机会和缺测计数。
* annual.csv 的数值均为比例。pr_S.csv 与 pr_activity.csv 按阈值从高到低，首点 (0,1) 为绘图起点。保留召回变化点、其前一点和末点，在召回恒定段略去中间重复横坐标。按顺序使用 recall 和 precision。无插值 AP 为每一步召回增量乘该步精确率之和。calendar_blocks.csv 覆盖全部日历块。
* alarm_metrics.csv 的 all 和 covered 各用全部下半年事件及存在有效发布机会的事件作分母。issues.csv 是逐次发报台账，h2_events.csv 是逐事件核对表，daily_issues.csv 包含所有 184 天，lead_distribution.csv 列 1–15 分钟各档。
* 另行配对部分见 selection.csv、pairing.csv、case_inclusion.csv、case_effects.csv。明细变化以比例计，case_effects.csv 汇总已乘 100，单位为百分点。连续评价无需这些配对条件。
