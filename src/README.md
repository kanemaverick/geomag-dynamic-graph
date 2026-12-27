# 源码与汇总结果（src/）

本目录收录 26 个分析与审计模块的**代码、测试、说明与汇总指标表**，结构沿用离线复现包 `evidence/` 的模块划分，便于与 `docs/DELIVERY.txt` 中的完整复现包对照。每个模块一般包含：

```
<module>/
├── README.md            模块说明、运行方式与数据依赖
├── RESULTS*.md          实测结论（部分模块为 METHODS / DESIGN / *-plan.md）
├── code/ 或 *.py        可执行脚本、模型源码与单元测试
├── tables/ 或 *.csv     汇总指标、事件表、预警台账、配对区间等
└── SHA256SUMS / checksums.json   原始离线包的文件清单（含未随仓库分发的大文件）
```

> **数据依赖**：需要原始小时文件的模块（`model`、`extension`、`physics`、`risk`、`blind`、`latency`、`polar` 等）请先按 [../data/README.md](../data/README.md) 重建 `hourly.npz` / `hourly_qc.npz` 并放到 `src/data/`；或向作者索取离线复现包 `evidence-full.zip` 后按模块 README 运行。
>
> **未随仓库分发的文件**：`*.npz`（逐时误差、矩数组、模型权重）、`*.csv.gz`（逐时预测/误差/拓扑表）、`*.zip`（权重包）、`*.jsonl`（逐轮训练日志）、模块内 `*.png`/`*.pdf` 插图、`audit/abg_deltas.csv` 与 `short/predictions_delta_all_seeds.csv`（逐时差值大表）。这些文件的字节数与 SHA-256 仍记录在各模块 `checksums.json` / `SHA256SUMS` 中，可用离线包核对。`src/audit/verify_all.py` 的 31 项离线检查需要完整 `evidence/` 目录（见 [../docs/附件离线复算.log](../docs/附件离线复算.log)）。

## 模块索引

本页收录原离线包的 26 个模块、DeepSeek 协作研究的 14 个模块，以及下文的 Codex 模块 `conditional_alert`。DeepSeek 协作研究包括 `early_alert`、`station_gain`、`quiet_alert`、`jump_followup`、`jump_evolution`、`jump_clock`、`jump_escalation`、`arrival_delay`、`async_alert`、`uncertain_alert`、`autonomous_alert`、`hour_delay`、`continuous_alert` 和 `station_structure`。新增模块独立复算，未计入原离线包的文件清单与校验值。

| 模块 | 内容 | 主要入口 |
|---|---|---|
| `data` | WDC Edinburgh 68 站 + OMNI2 小时数据管线、选站、QC 与审计 | `scripts/build_hourly.py`、`scripts/select_stations.py`、`tests/test_data_interface.py` |
| `physics` | 台站相关网络物理验证：事件配对、超叠加历元、有向滞后、站影响与图快照 | `code/scripts/run_physics.py`、`code/src/geomag_physics/`、`tests/` |
| `model` | 主实验：图神经网络 Dst 1–3 小时预报（2012–2024，WDC 68 站） | `code/exp_gnn_dst/scripts/`、`code/exp_gnn_dst/src/`、`tests/test_pipeline.py` |
| `extension` | 追加研究：2025 外推、缺站屏蔽（masked_2324）、带符号边与绝对值边 | `code/experiment.py`、`code/infer.py`、`code/score.py`、`code/test_plan.py` |
| [`early_alert`](early_alert/README.md) | Dst 首次越线的提前预警，比较四个分类器、物理模型及原图模型，核对虚警与发报延迟 | [结果](early_alert/RESULTS.md)、[复核记录](../docs/module-reports/early_alert/README.md)、`test_early.py` |
| [`station_gain`](station_gain/README.md) | 台站能否提供额外预警信息，比较同族模型、驱动类型、急始和越线阶段 | [结果](station_gain/RESULTS.md)、[复核记录](../docs/module-reports/station_gain/README.md)、`test_gain.py` |
| [`quiet_alert`](quiet_alert/README.md) | Bz 未持续南向且 Dst 未明显净降时的台站预警，约束虚警并逐年回放 | [结果](quiet_alert/RESULTS.md)、[复核记录](../docs/module-reports/quiet_alert/README.md)、`test_quiet.py` |
| [`jump_followup`](jump_followup/README.md) | 多站正跳后 24 小时成暴与回落随访，逐年检查三小时预警和虚警 | [结果](jump_followup/RESULTS.md)、[复核记录](../docs/module-reports/jump_followup/README.md)、`test_jump.py` |
| [`jump_evolution`](jump_evolution/README.md) | 正跳后四小时的南向驱动增强、纬度响应与回落速度，检验跨年虚警 | [结果](jump_evolution/RESULTS.md)、[复核记录](../docs/module-reports/jump_evolution/README.md)、`test_evolution.py` |
| [`jump_clock`](jump_clock/README.md) | 正跳后 1–3、4–6、7–24 小时首次越线风险，检验候报和冷却阻塞 | [结果](jump_clock/RESULTS.md)、[复核记录](../docs/module-reports/jump_clock/README.md)、`test_clock.py` |
| [`jump_escalation`](jump_escalation/README.md) | 分段风险、分级候报和冷却升级的批量对照及独立核算 | [结果](jump_escalation/RESULTS.md)、[复核记录](../docs/module-reports/jump_escalation/README.md)、`test_batch.py` |
| [`arrival_delay`](arrival_delay/README.md) | 台站与整链延迟下的重训、发报时钟及逐场挽回核对 | [结果](arrival_delay/RESULTS.md)、[复核记录](../docs/module-reports/arrival_delay/README.md)、`test_arrival.py` |
| [`async_alert`](async_alert/README.md) | 多路异步输入、断更补估及延迟发报的逐年对照 | [结果](async_alert/RESULTS.md)、[复核记录](../docs/module-reports/async_alert/README.md)、`test_async.py` |
| [`uncertain_alert`](uncertain_alert/README.md) | Dst 补估区间、过早发报与跨年虚警控制 | [结果](uncertain_alert/RESULTS.md)、[复核记录](../docs/module-reports/uncertain_alert/README.md)、`test_bands.py` |
| [`autonomous_alert`](autonomous_alert/README.md) | 连续候选筛选、发报条件与后期年度复核 | [结果](autonomous_alert/RESULTS.md)、[复核记录](../docs/module-reports/autonomous_alert/README.md)、`test_search_batch.py` |
| [`hour_delay`](hour_delay/README.md) | Dst 晚一小时的跨年预警与漏报分解 | [结果](hour_delay/RESULTS.md)、[复核记录](../docs/module-reports/hour_delay/README.md)、`test_one_hour.py` |
| [`continuous_alert`](continuous_alert/README.md) | Dst 晚一小时的独立补报与连续研究 | [结果](continuous_alert/RESULTS.md)、[复核记录](../docs/module-reports/continuous_alert/README.md)、`test_relay.py` |
| [`station_structure`](station_structure/README.md) | 台站空间特征、双分支网络与逐年重训 | [结果](station_structure/RESULTS.md)、[复核记录](../docs/module-reports/station_structure/README.md)、`test_structure.py` |
| `risk` | 附录探索性检验：宏观网络量对 3 小时内 Dst ≤ −50 nT 首次越线概率的边际贡献 | `code/`、`REPORT.md`、`metrics_summary.csv` |
| `blind` | 不读取历史 Dst 的独立回放对照 | `prep.py`、`fit.py`、`predict.py`、`score.py`、`verify.py` |
| `latency` | 延迟 1 小时发布的独立回放对照 | 同 `blind` 结构，`verify.py` |
| `polar` | BAS v2.0 极区台站对 Dst 与 AE 的独立历史回放（1997–2008） | `fit.py`、`predict.py`、`replay.py`、`verify.py` |
| `basdata` | BAS v2.0 与 OMNI2 极区数据重建 | `sources.py`、`build.py`、`verify.py`、`five.py`、`overlap.py` |
| `extdata` | 2025 年低覆盖独立资料审计（15/68 站有档） | `*.py`、`reports/` |
| `jumps` | 正相关图密度突增能否直接预警（固定判据检验） | `code/detector.py`、`code/run.py`、`code/test_detector.py` |
| `window` | 相邻 12 小时滑窗两端贡献（进入项 I、移出项 O、余项 R） | `code/`、`snapshot.csv`、`alerts.csv`、`verify.log` |
| `phase` | 12 小时相关窗的循环移位对照（49 场磁暴） | `code/`、`summary.csv`、`paired_changes.csv`、`raw_counts.csv` |
| `lead` | 事件预警的配对复核（提前量来源） | `replay.py`、`test_replay.py`、`ledger.csv`、`summary.csv` |
| `opportunity` | 逐时预测能否把早报机会排在前面（AP / AUROC） | `opportunity.py`、`test_opportunity.py`、`metrics.csv`、`contrasts.csv` |
| `readout` | 换用风险对照后极光带读出增幅的复核 | `replay.py`、`verify.py`、`test_readout.py`、`effect.csv` |
| `state` | 已知越线状态与预报误差来源（2006–2008 极区分层） | `state.py`、`test_state.py`、`verify.log`、`contrasts.csv` |
| `state2` | 首穿前预测偏差与 WDC 状态分层 | `state2.py`、`test_state2.py`、`bias.csv`、`contrasts.csv` |
| `pulse` | 北向 IMF 动压脉冲对照（Deep Blue 37 次事件） | `scripts/`、`tests/`、`pulse_summary_metrics.csv`、`PULSE_ANALYSIS_REPORT.md` |
| `short` | 公开压力扰动事件内的 SYM-H 5/10/15 分钟短时外推 | `source/src/`（由离线包 `short/source.zip` 解出）、`REPRODUCE.md`、`metrics_summary.csv` |
| `substorm` | SOPHIE 亚暴起始前后地面相关网络变化（2022） | `src/`、`results/per_event_table.csv`、`RESULTS_ZH.md` |
| `polar5` | 2006–2008 SOPHIE 网络档案与超叠加历元 | `src/`、`curves.csv`、`effects.csv`、`RESULTS_ZH.md` |
| `replay` | 2005 年历史回放复现 | `src/case.py`、`src/performance.py`、`src/scores.py`、`src/test_replay.py` |
| `replication` | 时间复验（发现集与独立复验） | `src/estimate.py`、`src/replay.py`、`src/independent.py` |
| `aecheck` | AE 与 OMNI/京都数据一致性复核 | `aecheck/`（见模块 README）、`monthly.csv`、`RESULTS_ZH.md` |
| `audit` | 跨模块独立复核与打包审计（31 项离线检查） | `verify_all.py`、`package.py`、`packcheck.py`、`README.md`、`REPRODUCE.md` |

## Codex 的十一轮独立研究

下列工作在原 26 个离线模块之后开展，单独记录核验范围。

|模块|研究问题|入口|
|---|---|---|
|[conditional_alert](conditional_alert/README.md)|Dst 迟到一小时，如何区分台站对迟到量补估和未来首次越线的贡献|[十一轮结果](conditional_alert/RESULTS.md) · [检验方案](conditional_alert/DESIGN.md) · [核验记录](../docs/module-reports/conditional_alert/README.md)|

## 典型离线复核命令

```sh
# 轻量模块：只读封存表，无需原始数据、权重或 GPU
cd src/blind      && python -B verify.py
cd src/latency    && python -B verify.py
cd src/polar      && python -B verify.py
cd src/replay     && python -B src/test_replay.py

# 需要完整 evidence/ 目录（离线复现包解压后）
cd evidence && python -X utf8 -B audit/verify_all.py
```

各模块的具体依赖、Python/NumPy 版本与输出说明以模块内 `README.md` 为准；中文结论见各模块 `RESULTS*.md`，并汇总于 [../docs/module-reports/](../docs/module-reports/)。

## 版本与校验

- 离线复现包完整清单：26 个模块、929 个文件、196,133,694 字节；`evidence-full.zip` 为 170,342,860 字节，SHA-256 `dacea15fbd8c0686c6e5485496f48dee0b72801779112aaa3199feb79e241f91`，4 个分包各小于 45 MB（见 [../docs/DELIVERY.txt](../docs/DELIVERY.txt)）。
- 本仓库为公开精简版：删去原始观测、逐时大表、权重、压缩包与字体二进制，保留代码与汇总表；模块内 `checksums.json` / `SHA256SUMS` 仍记录原始文件指纹，便于与离线包逐项核对。
- 复核记录与日志见 [../docs/复核记录.md](../docs/复核记录.md)、[../docs/附件离线复算.log](../docs/附件离线复算.log)、[../docs/Word核验记录.md](../docs/Word核验记录.md)、[../docs/课件核验记录.md](../docs/课件核验记录.md)。
