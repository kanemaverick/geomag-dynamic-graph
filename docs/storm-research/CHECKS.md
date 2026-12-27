# 两条预警研究线的归档核对

[阶段小结](README.md) · [试训与校正](pilot/README.md) · [文件清单](manifest.json) · [离线复算脚本](verify.py)

## 来源与范围

本次将两条研究线的已发布版本收入同一分支，保留各自的提交历史。共同起点是[组员原版 77c39db](https://github.com/kanemaverick/geomag-dynamic-graph/tree/77c39dbb2ac2b96fb7cd8f1234ffe9f955a1f7d4)。

|研究线|归档依据|相对共同起点独有的新增文件|其中 CSV|合并后通过的测试|
|---|---|---:|---:|---:|
|DeepSeek 协作研究|[8605fbc](https://github.com/ly1787202547-stack/geomag-dynamic-graph/commit/8605fbcbd0f1fbd4762cf699d8ebd2c334548a20) · [原项目 PR #1](https://github.com/kanemaverick/geomag-dynamic-graph/pull/1)|610|293|265|
|Codex 独立研究|[22a9803](https://github.com/kanemaverick/geomag-dynamic-graph/commit/22a980347da4997c41634c6776f2cb59bbf820d9)|250|45|436|

两个版本各自增加的源码、登记、报告、测试和表格共 860 份。归档时逐一比对 Git 文件对象及模式，全部与来源一致。双方共同修改的 [src/README.md](../../src/README.md) 单独合并了模块索引。归档分支另在[仓库首页](../../README.md)补充阅读入口，在本目录补齐短训练与跨研究线的汇总。原仓库主分支、基线标签和原有 PR 不随归档修改。

两条线均研究小时 Dst 首次越线。DeepSeek 协作线包含人机协作提出的方案、程序实现与独立复核。Codex 研究的七年评价期已用于方案开发。两条线有共同输入与共同历史对照，不能视作相互独立的两份泛化证据。

## 用公开文件复算

在已检出本分支的仓库根目录执行下列命令。Python 3.12 标准库即可，无需联网、模型权重或原始观测。脚本只读文件，不启动训练。

```sh
python -B docs/storm-research/verify.py
```

|可下载的表|行数|可复核的内容|
|---|---:|---|
|[十年逐年对照](annual.csv)|40|两种 Dst 延迟、A 与 J 两种规则各 10 年，对照[原始年度计数](../../src/autonomous_alert/tables/warnings.csv)|
|[台站结构实验](structure.csv)|25|每批一个主候选，从各批年度表计算两个时期和两种发报规则的计数，与[批次登记](../../src/station_structure/PROGRESS.md)交叉核对|
|[Codex 跨轮对照](codex.csv)|235|从[年度表](../../src/conditional_alert/tables/README.md)计算七年合计、相对 J 的逐年虚警变化和删去任一年后的最小早报差|

共 300 行。Codex 表的 210 个常规时钟位置中包含重复对照与历史 J。其余 25 行采用额外延迟或缺测情景，与 J 的差值留空。程序还检查两条线中 J 的七年计数、试训误差、含站与去站的十年补估、R06 的分时效误差以及 R11 的同场转移。

[清单](manifest.json)记录两条研究线新增的 860 个文件、两个索引以及本次新增的汇总材料，清单自身除外。摘要算法为 SHA-256，统一把 CRLF 还原为 LF，便于 Windows 与其他平台共同核对。只下载单份表格时可直接阅读，如要运行完整核对请保留整个仓库目录。

## 模块与测试

合并后使用 Python 3.12 在 CPU 环境逐模块运行。以下是本次实际通过的测试数。用于检查数值实现与数据汇总的测试，不计入模型训练轮次。

|DeepSeek 协作研究|主要问题|测试|原核验记录|
|---|---|---:|---|
|[early_alert](../../src/early_alert/RESULTS.md)|直接预测首次越线|13|[核验](../module-reports/early_alert/README.md)|
|[station_gain](../../src/station_gain/RESULTS.md)|台站的增量信息|12|[核验](../module-reports/station_gain/README.md)|
|[quiet_alert](../../src/quiet_alert/RESULTS.md)|弱驱动下的台站贡献|8|[核验](../module-reports/quiet_alert/README.md)|
|[jump_followup](../../src/jump_followup/RESULTS.md)|多站正跳后越线比例|10|[核验](../module-reports/jump_followup/README.md)|
|[jump_evolution](../../src/jump_evolution/RESULTS.md)|正跳后的演化|9|[核验](../module-reports/jump_evolution/README.md)|
|[jump_clock](../../src/jump_clock/RESULTS.md)|正跳与越线时机|10|[核验](../module-reports/jump_clock/README.md)|
|[jump_escalation](../../src/jump_escalation/RESULTS.md)|候报与升级|11|[核验](../module-reports/jump_escalation/README.md)|
|[arrival_delay](../../src/arrival_delay/RESULTS.md)|到达延迟与检验时钟|9|[核验](../module-reports/arrival_delay/README.md)|
|[async_alert](../../src/async_alert/RESULTS.md)|多路异步输入|11|[核验](../module-reports/async_alert/README.md)|
|[uncertain_alert](../../src/uncertain_alert/RESULTS.md)|迟到量补估与不确定性|11|[核验](../module-reports/uncertain_alert/README.md)|
|[autonomous_alert](../../src/autonomous_alert/RESULTS.md)|规则搜索与方案 J|5|[核验](../module-reports/autonomous_alert/README.md)|
|[hour_delay](../../src/hour_delay/RESULTS.md)|一小时延迟与规则 K|6|[核验](../module-reports/hour_delay/README.md)|
|[continuous_alert](../../src/continuous_alert/RESULTS.md)|连续规则搜索|17|[核验](../module-reports/continuous_alert/README.md)|
|[station_structure](../../src/station_structure/RESULTS.md)|25 批台站结构检验|133|[核验](../module-reports/station_structure/README.md)|

DeepSeek 各模块按[依赖说明](../../src/early_alert/requirements.txt)准备环境，分别进入各模块目录运行 `python -B -m pytest -q -p no:cacheprovider`，仅执行该模块的 `test*.py`。部分模块复用同名导入，需要在各自目录分别执行。

|Codex 独立研究|通过项数|
|---|---:|
|[基础模块与各轮年度表测试](../../src/conditional_alert/README.md)|124|
|[R02 数值实现](../../src/conditional_alert/r02/README.md)|33|
|[R03 数值实现](../../src/conditional_alert/r03/README.md)|16|
|[R04 数值实现](../../src/conditional_alert/r04/README.md)|46|
|[R05 数值实现](../../src/conditional_alert/r05/README.md)|39|
|[R06 数值实现](../../src/conditional_alert/r06/README.md)|14|
|[R07 数值实现](../../src/conditional_alert/r07/README.md)|32|
|[R08 数值实现](../../src/conditional_alert/r08/README.md)|31|
|[R09 数值实现](../../src/conditional_alert/r09/README.md)|22|
|[R10 数值实现](../../src/conditional_alert/r10/README.md)|36|
|[R11 数值实现](../../src/conditional_alert/r11/README.md)|43|

Codex 的 [R01—R11 结果](../../src/conditional_alert/RESULTS.md)和[核对记录](../module-reports/conditional_alert/README.md)均保留。使用 `python -B -m unittest discover -s src/conditional_alert/tests -t src`，并依次将末级目录 `tests` 换为 `r02` 至 `r11`。此外，分别运行该模块下的 `check_history.py`、`check_development.py` 及 `check_r02.py` 至 `check_r11.py`。12 个检查程序均通过，与 701 项测试分开统计。

本次归档未重新拟合研究模型，未开启新一轮或追加测试年份。前述检查不包含对原版全部模块的重跑。原始观测、逐时预测、权重、本机作业记录和离线课程包遵循[仓库协作约定](../../CONTRIBUTING.md)保留在本地。数据出处及获取条件见[数据说明](../../data/README.md)。
