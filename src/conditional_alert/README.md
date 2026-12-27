# Dst 迟到一小时的首次越线预警

研究问题是，已知太阳风和可见的历史 Dst 后，台站读数能否帮助区分两种情形。一种是 Dst 已经越线，观测还未送达。另一种是 Dst 仍在阈值以上，接下来一至两小时才会首次越线。两者需要的发报决策不同。

**现有开发证据支持保留 J。** 在 2015–2021 已见年份，台站读数能使部分事件提前发报，但尚未证明在每年虚警均不增加的条件下有稳定增益。新候选未进入后期评测。旧系统的十年回放另列。

|检验|结果与核查入口|
|---|---|
|历史参照|[A 与 J 的历史重放](RESULTS.md#历史参照重放hist) · [年度复算](check_history.py)|
|R01 台站信息和组合策略|[两阶段消融、逐年限制与未入选原因](RESULTS.md#r01-开发期的两项检验) · [方案](DESIGN.md)|
|R02 四条并行路线|[不同模型与各自参照的差](RESULTS.md#r02-四条并行路线的开发比较) · [四个计算包](r02/README.md)|
|R03 固定结构复测|[主效应、时间分配和全缺测保护](RESULTS.md#r03-三项结构复测) · [三个计算包](r03/README.md)|
|R04 发报时机和逐年约束|[四个配对试验](R04.md) · [实现与交叉测试](r04/README.md)|

详见[结果和限制](RESULTS.md)、[年表与字段](tables/README.md)和[核验记录](../../docs/module-reports/conditional_alert/README.md)。按年汇总可直接复算。完整重训需要另行取得数据。

## 复跑

推荐使用 Python 3.12、NumPy 1.26.4 和 SciPy 1.14.1。在仓库根目录执行以下命令。测试只在内存中生成数据，无需网络、GPU 或权重。

```sh
python -B -m unittest discover -s src/conditional_alert/tests -t src
cd src
python -B -m conditional_alert.tests.test_isolation
```

第二条程序用固定参数推导各时距的解析概率，并分别改变覆盖率和站值。输出的是程序检查结果，不能用于估计磁暴提前率。

## 文件和输入

|文件|用途|
|---|---|
|[features.py](features.py)、[station_audit.py](station_audit.py)|按可见时钟生成太阳风、可见 Dst 与台站特征，核对按年冻结的入网条件、缺测和差分|
|[slot_contract.json](slot_contract.json)、[feature_names.json](feature_names.json)|统一 49 列的名称、位置和风险模型使用的 12 个语义列|
|[inputs.py](inputs.py)、[fit.py](fit.py)|可见特征与监督标签分开传入，拟合 Student t 分布、条件风险和分类对照|
|[predict.py](predict.py)、[audit.py](audit.py)|传播迟到观测的不确定性，校验概率质量、分布误差、验证预算和积分点数敏感性|
|[policy.py](policy.py)、[development.py](development.py)、[ranking.py](ranking.py)|生成等待收益标签，按小时回放发报，按固定年度规则比较九组系统候选|
|[tests](tests/)|合成输入、梯度与边界检查、对照组隔离、冷却和去一年比较|

在 `src` 下可以用以下小例子检查模型接口。训练和演示输入都是人工构造的，打印值仅检验接口。

```python
from conditional_alert.tests.examples import synthetic
from conditional_alert.fit import fit_components
from conditional_alert.predict import predict

training, visible, *_ = synthetic()
components = fit_components(training, "S", references=False)
out = predict(components, components, visible, points=32)
print(out["R"].shape, out["E"].shape)
```

真实历史回放另需按授权取得的逐时地磁台站观测、太阳风和 Dst，按折生成的站网与质控掩码，以及历史系统的冻结规则和逐年模型。数据来源与重建见[数据说明](../../data/README.md)和[致谢](../../DATA_AND_ACKNOWLEDGEMENTS.md)。公开版不分发原始观测、逐时预测、历史权重或私有目录适配器。仅用仓库中的合成数据无法复算历史发报成绩。

## 旧系统的独立重放

[历史对照结果](RESULTS.md#历史参照重放hist)和[汇总表说明](tables/README.md)列出 A、J 在 2015–2024 年的对照。用以下命令可从年度计数再算分期总数和成对区间。命令从仓库根目录执行，不调用观测或模型。

```sh
python -B src/conditional_alert/check_history.py
```

## 如何检验发报时刻

[metrics.py](metrics.py) 按小时回放单臂预测，提供平均精度 AP、Brier 分数、可靠性分箱与按年配对重抽样。`choose` 只用于前一年的验证集，固定所选门槛后再调用 `apply_cutoff` 评价下一年。`replay` 接收已经确定的原始触发布尔向量，禁止把无资格时点提前从时钟删除。

从仓库根目录执行 `python -B -m unittest discover -s src/conditional_alert/tests -t src -p test_metrics.py`，可用人工事件逐项对比单臂、模型验证和系统回放的输出。参见[合并时刻示例](RESULTS.md#人工事件的冷却与合并)。

## 并行开发路线

[R02 研究设计](R02.md)分别检验台站条件残差、直接时间窗分类、时效鲁棒性与补报净收益。该轮使用已见开发年份，独立于 R01 原九组策略选型。路线登记不代表验证结果。

四个模型的公开核心、依赖版本与新增合成测试见[运行说明](r02/README.md)。从根目录执行 `python -B -m unittest discover -s src/conditional_alert/r02 -t src`。

[R03 配对检验](R03.md)在已见开发数据上逐项检验保留站值主效应、只重分配近窗概率和全网缺测时关闭站值附加项。对补报训练另列早年动作记录的必要性。

## 复算 R01 开发年表

在仓库根执行 `python -B src/conditional_alert/check_development.py`，可从[三张开发年表](tables/README.md#r01-开发年表)核对台站配对差、逐年约束、扰动与九组策略排序。脚本只用 Python 标准库。见[开发期的两项检验](RESULTS.md#r01-开发期的两项检验)。

## 复算 R02 配对差

在仓库根执行 `python -B src/conditional_alert/check_r02.py`，可从[并行路线年表](tables/README.md#r02-并行路线年表)和历史对照表复算[开发比较](RESULTS.md#r02-四条并行路线的开发比较)。只用 Python 标准库。

## 复算 R03 结构对比

在仓库根执行 `python -B src/conditional_alert/check_r03.py`，可用标准库核对[年度表](tables/README.md#r03-配对检验年表)里的预设配对和年度差。缺测保护的情景、自然样本支持与外推限制见[结构复测结果](RESULTS.md#r03-三项结构复测)。

## R04 发报时机与年度约束

[拟合前的四项配对方案](R04.md)固定主要输入，分别检验年度损失、首次越线路径、场内排序和三小时冷却。本轮只研究已见开发年份。公开计算包与[合成核验入口](r04/README.md)可独立运行。

## R05 联合轨迹与跨年风险

[拟合前登记](R05.md)以同一套联合轨迹分数为参照，分别检验条件误差尺度、训练年份支持、站值与驱动交互、高分负例损失。所有结论限已见开发数据。

[四个计算包及合成检查](r05/README.md)复用上轮的联合首达接口。逐年残差库的保守分和决策头仅用于排序。

## R06 只提前取得最新一小时站值

[拟合前设计](R06.md)固定太阳风、Dst 和旧台站时钟，区分补估误差、真正早报、覆盖信息和同期历史背景的影响。

[数值函数与合成检查](r06/README.md)包括同步滞后的旧站特征、三种背景、同掩码伪值、四步连续量和两种分类目标。

## R07 限制最新站值的影响并检查提前触发

[拟合前设计](R07.md)把有限修正与全量重新拟合、仅用覆盖的基础模型分开比较，并核对整场损失、同站连续扰动和历史分数漂移。

[实现及合成检查](r07/README.md)包括固定偏置拟合、整场提前机会损失、同站配对及历史修正。全年排名仅作事后检查。

[R08 预登记](R08.md)检验低磁纬台站分区、三小时净变化、保掩码假分区及太阳风交互。仅用已见开发年份。

[R08 数值实现与测试](r08/README.md)包括低磁纬分区、四步残差、固定置换与太阳风交互。

[R09 预登记](R09.md)检验严格前推的两路风险融合，并用多阈值学习、台站消融和驱动交互检查更早发报的条件。

[R09 数值实现与测试](r09/README.md)包括前推融合、分数替换、可见驱动交互及相邻阈值学习。

[R10 预登记](R10.md)分开检验发报次数限制、风险排序与最新台站读数对早报和虚警的影响。

[R10 核心与合成检查](r10/README.md)包括共同站集、高分负例权重、验证年限额和离线诊断。

[R11 预登记](R11.md)在训练时直接比较提前时点、越线当小时和高分非事件时点。

[R11 核心与合成检查](r11/README.md)包括训练配对、磁经区对照、发报时点变换和离线机会核对。
