# 台站响应与可见太阳风耦合的交互

检验的问题是，已经保留台站主效应、风和覆盖交互后，再让台站响应随当时的耦合量变化，能否改善首次越线前 1 至 2 小时的预警。成对设计只增加 14 列交互，不能据此区分模型容量与物理机制。

核心使用 NumPy 和同一项目的 `conditional_alert.r04.joint_path`。安装项目后，在本目录的父目录运行以下纯合成测试。

```sh
python -B -m unittest station_context.test_station_context
```

## 可见设计

每个时刻一行 49 列浮点特征，先按训练资料完成标准化并截断到 ±8。按零起点，风和可见 Dst 占 0–24、35–38，覆盖占 43–48，台站响应占 25–34、39–42。风、台站最晚可用至发报前一小时，Dst 至前两小时。标准化即时耦合量位于第 14 列。门值为 `g = tanh(X[:,14]/2)`，允许正、负及零。扩展矩阵由原列和逐行乘 g 的交互列组成，不再定标。

- context 保留全部 98 列。additive 仅将第二块的 14 个台站响应位置置零。
- W 只留风和可见 Dst，M 再加覆盖。两块使用一致的列掩码。
- N42 在响应的观测掩码上使用同宽伪值。由原方法按年度原始时钟生成一次，再用原训练范围的统计量填充和标准化。两块复用同一行的伪值，交互不重抽。

`design` 接收未屏蔽的标准化输入及可选伪值。若已用 `joint_path.view_x` 得到对应视图，则直接传入 `expand_view`、`fit_view` 或 `predict`。以下合成例子将拟合和预测行分开，仅演示调用。

```python
import numpy as np
from conditional_alert.r04 import joint_path
from station_context import fit_view, predict

rng = np.random.default_rng(16)
x = rng.uniform(-2, 2, (240, 49))
y = rng.normal(0, 15, (200, 4))
d = rng.uniform(-45, 0, 40)
fit = fit_view(x[:200], y, "context")
bank = joint_path.EmpiricalPaths(fit.residual)
score, absolute_mean, detail = predict(fit, bank, x[200:], d, "context")
```

## 预测与检查

真实使用时，每个拟合响应为同一年 Dst[t−1…t+2] 分别减去 Dst[t−2]。先在连续时钟上排齐四个值，再筛合资格且随访完整的起点。验证和评价仍按完整发报时钟出分。均值模型为四输出岭回归，斜率惩罚系数 0.02，截距不罚。各视图使用同一批起点，分别拟合均值与整行联合残差。样本内残差可能低估预测离散度。

每条轨迹依次检查 −1、0、1、2 小时的绝对值是否小于等于 −50 nT，只记首次越线。首达为 1 或 2 小时的两类概率之和给出分数。关闭全部交互只用于核对原均值，不能代替固定外部参照。实测 Bz 分层和虚警分组均在动作完成后进行。
