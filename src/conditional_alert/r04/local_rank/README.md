# 越线前后的局部排序

目的在于检验一个固定改动能否把更高的分数留给提前 1 至 2 小时的机会。每小时只根据当时可见的一行特征出分。哪一场、离越线多久、是否已越线，只在离线标注、拟合或回放时使用。

## 最小运行

需要 Python 3.10 以上和 NumPy 1.26。在包含 local_rank 的目录执行以下命令。测试数据均由程序生成，不读取观测文件。

```sh
python -B -m unittest local_rank.test_local_rank
```

可按以下顺序使用数值核心。

```python
import numpy as np
from local_rank import year_block, training_plan, fit, score
from local_rank.test_local_rank import sample

data = sample()
block = year_block(**data)
plan = training_plan([block], 2000, 2000)
x = np.random.default_rng(7).normal(size=(len(data["t"]), 49))
head = fit(x[block["rows"]], plan, with_pair=True)
ranking, checks = score(x, head)
```

此例只演示接口。使用实际数据须分开训练、验证和评价，预处理只用拟合段。年度 UTC 小时从 0 开始，发报时钟为 61 至 n−3。太阳风和台站可见至 t−1，Dst 可见至 t−2。资格要求 Dst 在 t−25 至 t−2 全部实测且严格大于 −50 nT。每场首次越线 e 满足前 24 小时均高于 −50 nT、当前值小于等于 −50 nT。缺测不能伪作观测。

## 训练

- year_block 接收逐小时布尔资格、随访完整标志 t+4<n、全年事件小时序列、匹配事件小时、提前量和标签 Dst[t−1]。只在 [t−1,t+4] 内匹配，未匹配时事件小时为 −1、提前量为 99。训练保留所有合资格且随访完整的小时。
- training_plan 顺序拼接连续年份。每场正例为 e−2、e−1，反例按 e−4 与 e−3、e、e+1 分成三类。只配同年同场的有效行。每个成对事件等权，场内按实际存在的反例类等分，各类再均分到配对。缺一侧保留逐时损失。配对数不能当作独立事件数。
- fit 对全部训练行取平均二元交叉熵，对斜率加 0.0005 倍平方范数的一半。开启 with_pair 时，再加 0.005 倍加权平均 softplus(反例线性分−正例线性分)。截距不罚。双精度牛顿法按 2048 行分块求导，梯度最大绝对值不超过 1e−8 算收敛，无可用配对或无法收敛会报告失败。
- model.design 使用预先标准化并截断到 ±8 的 49 列。按零起点，风和可见 Dst 占 0 至 24、35 至 38，覆盖占 43 至 48，响应占 25 至 34、39 至 42。paired 和 point 同用全部列。W 只留风和 Dst，M 再加覆盖。N42 用同掩码伪值替换响应，在年内原始小时顺序生成，按训练样本拟合中位数、均值和标准差。关闭的列在标准化后置零。
- score 以 0.5 + atan(线性分/8)/π 保持排序，检查数值饱和和新增同分。输出只表示风险顺序，不能当作概率。

## 动作回放

timeline 接收外部给定的全年原始触发向量。cool3 从上次实发起算，间隔 1 或 2 小时拦截，间隔 3 小时放行。merge24_same_raw 复用原始触发，相邻间隔不超过 24 小时连链，分开记录链首和实际匹配。事件和发报各至多匹配一次。event_trace 分开记录过早触发、实际发出、挡住某个提前小时、随后恢复提前和整场失去提前。它们是回放诊断，不能作为在线输入。
