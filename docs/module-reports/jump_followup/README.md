# 正跳随访与预警核验

[主要结果](../../../src/jump_followup/RESULTS.md) · [源码与命令](../../../src/jump_followup/README.md) · [事前约定](../../../src/jump_followup/DESIGN.md) · [补充约定](../../../src/jump_followup/SUPPLEMENT.md)

1. 在本轮拟合前提交 d15e32c 固定设计。2015–2024 主期与 2025 低覆盖档在前期研究中均已有部分结果。采用[既有数据版本](../early_alert/README.md)与单线程 CPU。2012–2021 的固定选站与质控参考期使早期年份不能充当真实的实时盲测。
2. 11 个向前切分各拟合 4 个三小时模型。训练只使用对应年份之前且早于验证年的样本。逐小时特征可统一缓存，标准化、权重与参数按折训练。读取回放指标前写入 [132 行验证表](../../../src/jump_followup/tables/locked.csv)，LF 下 SHA-256 为 `5d21e329d0c8130b418313aba6113586220092c6ed569b841037c1955d6d3ce0`。读回阈值逐行复算验证计数，全部一致。与[前轮](../../../src/quiet_alert/tables/frozen.csv)重叠的 32 个年度、规则、模型组合阈值与验证提前数均相同。
3. [396 行回放](../../../src/jump_followup/tables/warnings.csv)覆盖 11 年、两种冷却合并规则、6 个方案和 3 种到达情景。逐场提前与虚警首时刻用[独立游标](../../../src/quiet_alert/cursor.py)复核，含延迟计数再由[独立时钟函数](../../../src/early_alert/timing.py)核对。主期 17 场有正跳后提前机会，5 个年份没有此类机会。两场提前改善已对照正跳时间、首次越线及基础发报时间。两场属同一个月，两种规则使用同一批事件。
4. 单独从主期原始水平场分量重算水平场模和差分，逐年用排序中位数、24 小时静稳条件及按序冷却重建，271 次正跳时间与随访编码全部一致。对各年完整随访，另用[独立计数](../../../src/jump_followup/follow_audit.py)直接扫 Dst，检查完整性、越线位置和此前 24 小时。已逐年核对 11 个 Ebre 年表指纹，排除 SI− 后共有 187 条正向记录，正式档与暂定档分别列在[清单](../../../src/jump_followup/tables/sources.csv)。
5. 主回放后另在 6f9fdad 写明补充对照，未重调主模型。[配对分析](../../../src/jump_followup/tables/control.csv)逐年复核取消 E 限制的完整模型相对基础的提前、命中和虚警差，与原回放一致。初判和更新使用相同外推样本。按年份重抽样只描述现有 10 年的差异，未作正式非劣性证明。
6. 四模块合计 43 项测试通过，其中新增 10 项。包括阈值同分、缺站、删失、共同站回落、方向门槛、日期边界、并列风险分和逐场警报账目。未发布原始观测、逐时特征、模型、目录原文或内部会话。

在仓库根目录运行公开表和合成测试。

```sh
python -B -m pytest -q -p no:cacheprovider src/early_alert/test_early.py src/station_gain/test_gain.py src/quiet_alert/test_quiet.py src/jump_followup/test_jump.py
```
