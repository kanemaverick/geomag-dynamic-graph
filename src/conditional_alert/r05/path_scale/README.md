# 联合轨迹的条件误差尺度

本包检验当前可见状态能否帮助描述四个预测小时的误差。依赖 NumPy 和同一项目的 `conditional_alert.r04.joint_path`。均值拟合、轨迹对齐、全库索引和首次越线概率沿用既有实现。

每条历史轨迹有四项误差，对应发报时刻前一小时、当小时、后一小时和后两小时。三个尺度输入依次为最近可见 Dst 绝对变化、即时耦合量和动压。使用拟合段已定的标准化。在轨迹拟合行上逐列拟合 log(1+|误差|)，损失为 SSE/(2n) 加 0.1/2 倍斜率平方和，截距不罚。将预测值减去该列拟合预测的行均值，截到 ±log 2 后取指数，尺度范围为 0.5 到 2。

```python
from conditional_alert.r04.joint_path import early, fit
from conditional_alert.r05.path_scale import ScaledPaths, fit_scale

model = fit(x_train, y_train)
scale = fit_scale(u_train, model.residual)
bank = ScaledPaths(model.residual, scale.predict(u_train))
mu = model.absolute_mean(x_now, dst_visible)
s_now = scale.predict(u_now)
out = bank.forecast(mu, s_now)
score = early(out.joint)
shift = bank.mean_shift(s_now)
```

所有矩阵使用 float64。x 为均值特征，y 为四小时 Dst 分别减去同一可见 Dst 基点，u 为三个已标准化的可见量。调用方须保证训练与查询时钟合规。对每条历史误差向量 r，逐列按 `mu + (r / s_fit) * s_now <= -50.0` 判定，不挪项，等号计越线。二分搜索仅改变查询顺序，位集合保留同一行的四个分量。将 16 类组合还原为首次越线的五类质量，分数为提前一、两小时的概率之和。

回归均值保持固定。标准化残差不再强制居中，预测分布相对于回归均值的偏移是当前尺度乘标准化残差的逐列均值。样本内残差不能保证样本外校准。测试包含等号邻值、整行配对反例、全单位尺度退化和小块逐条穷举。

从以 src 为包根的仓库运行以下纯合成检查。

```sh
python -B -m unittest discover -s src/conditional_alert/r05/path_scale -t src -v
```
