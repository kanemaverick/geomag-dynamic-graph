# 有限修正、整场提前机会与排序诊断

使用 Python 3.11 或以上及 NumPy，在仓库根执行合成测试。

```sh
python -B -m unittest discover -s src/conditional_alert/r07 -t src
```

[预登记设计](../R07.md)说明共同的时钟、比较顺序和范围。[上一轮特征函数](../r06/r06_core.py)提供 C、S 及伪值输入。程序只提供可移植数值实现与小型测试，逐折原始资料和已拟合参数留在本地。

|文件|输入及作用|
|---|---|
|[r07_offset.py](r07_offset.py)|`fit_offset(z,x,y)` 固定 C 的线性预测，x 只有九个新特征。`shift` 和 `adjust` 先求未截断贡献，再按预定上限生成 B。|
|[event_loss.py](event_loss.py)|`fit_pair(X,event_id)` 用 −1 标负例，正例按跨年唯一事件键分组。先从零拟合 P 再初始化 G，最多 160 步，梯度无穷范数阈值 1e−7，逐步核原目标下降。部署的 `predict` 不用分组。|
|[persistent.py](persistent.py)|`persistence` 仅用 t−2 和 t−1 共同有效站。负对照固定为后一个时点的站序在各自交集内循环右移一位。各臂扩展到 79 槽，使用同一求解规格。|
|[drift.py](drift.py)|`reference` 取拟合行中位数。`annual` 每年独立调用，仅使用每行之前的合资格原始线性值，输出修正后线性值及窗口状态。|
|[rank_trace.py](rank_trace.py)|只在已有原始触发和三小时冷却发报锁定后做全年回看。`trace` 输入单年合资格时点到分数的映射、全年事件和两组时刻，`compare` 分开比较触发次数和排名。不得用回看结果调整动作。|
